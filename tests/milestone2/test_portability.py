import hashlib
import shutil

import pytest

from src.common.data_io import load_split
from src.common.paths import (
    repository_artifact,
    require_checkpoint,
    require_feature_cache,
    resolve_dataset_root,
)
from src.milestone2.common.data import PROJECT_ROOT, make_loader
from src.milestone2.detection.pipeline import Pets as DetectionPets
from src.milestone2.segmentation.run import Pets as SemanticPets


def test_relocated_frozen_loaders(tmp_path, monkeypatch):
    original_data = resolve_dataset_root(PROJECT_ROOT)
    monkeypatch.delenv("OXFORD_PET_DATA_ROOT", raising=False)
    copy = tmp_path / "relocated pet checkout"
    shutil.copytree(PROJECT_ROOT / "splits", copy / "splits")
    for relative in ("results/data_audit.json", "milestone2/stage00/frozen_m1_baseline.json"):
        target = copy / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(PROJECT_ROOT / relative, target)
    elsewhere = tmp_path / "other working directory"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    with pytest.raises(FileNotFoundError, match="OXFORD_PET_DATA_ROOT") as error:
        load_split(copy, "train")
    assert error.value.filename == str(copy / "data")

    dataset = copy / "data"
    (dataset / "annotations/trimaps").mkdir(parents=True)
    (dataset / "images").mkdir()
    for name in ("trainval.txt", "test.txt", "list.txt"):
        shutil.copyfile(original_data / "annotations" / name, dataset / "annotations" / name)
    for split, count in (("train", 2944), ("val", 736), ("test", 3669)):
        original = load_split(PROJECT_ROOT, split, dataset_root=original_data)
        relocated = load_split(copy, split)
        keys = ("image_id", "label", "official_index")
        assert len(relocated) == count
        assert [[r[k] for k in keys] for r in relocated] == [[r[k] for k in keys] for r in original]
        for key in ("image_path", "trimap_path"):
            assert all(r[key].is_relative_to(dataset) for r in relocated)
            shutil.copyfile(original[0][key], relocated[0][key])

    manifest = copy / "splits/split_manifest.json"
    assert hashlib.sha256(manifest.read_bytes()).hexdigest() == (
        "f2997ac6ae958b7da1a34028bef47506b98c6646cb07ef7c6309671e4fc84f21"
    )
    external = tmp_path / "external dataset"
    dataset.rename(external)
    monkeypatch.setenv("OXFORD_PET_DATA_ROOT", str(external))
    images, labels = next(iter(make_loader("val", project_root=copy, batch_size=1)))
    assert images.shape == (1, 3, 224, 224)
    assert len(labels) == 1
    assert SemanticPets("val", project_root=copy)[0][1].shape == (256, 256)
    monkeypatch.setenv("OXFORD_PET_DATA_ROOT", "missing")
    assert DetectionPets("val", project_root=copy, dataset_root=external)[0][0].shape[0] == 3
    with (external / "annotations/list.txt").open("ab") as stream:
        stream.write(b"# changed")
    with pytest.raises(ValueError, match="File changed"):
        load_split(copy, "val", dataset_root=external)


def test_missing_artifacts_report_the_expected_path(tmp_path):
    cache = tmp_path / "features/train.npy"
    checkpoint = tmp_path / "checkpoints/best.pt"
    for check, path, label in (
        (require_feature_cache, cache, "feature cache"),
        (require_checkpoint, checkpoint, "checkpoint"),
    ):
        with pytest.raises(FileNotFoundError, match=label) as error:
            check(path)
        assert error.value.filename == str(path)
    assert repository_artifact(tmp_path, r"checkpoints\best.pt") == checkpoint
    for path in ("/other/best.pt", r"C:\old\best.pt", "../old/best.pt"):
        with pytest.raises(ValueError, match="repository-relative"):
            repository_artifact(tmp_path, path)
