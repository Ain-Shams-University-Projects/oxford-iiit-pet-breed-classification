import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from src.common.audit_dataset import read_list
from src.common.make_splits import split_trainval
from src.common.paths import resolve_dataset_root


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_reproducible_stratified_split():
    labels = np.repeat(np.arange(37), 10)

    train, val = split_trainval(labels)
    train_again, val_again = split_trainval(labels)

    assert np.array_equal(train, train_again)
    assert np.array_equal(val, val_again)
    assert len(train) == 296
    assert len(val) == 74
    assert np.intersect1d(train, val).size == 0

    assert np.array_equal(
        np.sort(np.concatenate([train, val])),
        np.arange(370),
    )
    assert np.array_equal(
        np.bincount(labels[train], minlength=37),
        np.full(37, 8),
    )
    assert np.array_equal(
        np.bincount(labels[val], minlength=37),
        np.full(37, 2),
    )


@pytest.mark.parametrize(
    "labels",
    [
        np.arange(37, dtype=float),
        np.arange(37).reshape(1, 37),
        np.array([0, 1, 2]),
    ],
)
def test_invalid_labels_are_rejected(labels):
    with pytest.raises(ValueError):
        split_trainval(labels)


def test_saved_files_match_official_metadata():
    folder = PROJECT_ROOT / "splits"
    manifest = json.loads(
        (folder / "split_manifest.json").read_text(
            encoding="utf-8"
        )
    )
    annotations = resolve_dataset_root(PROJECT_ROOT) / "annotations"

    assert manifest["seed"] == 480
    assert manifest["val_fraction_of_trainval"] == 0.20

    for name, expected in manifest["annotation_sha256"].items():
        assert hashlib.sha256(
            (annotations / name).read_bytes()
        ).hexdigest() == expected

    for name, expected in manifest["artifact_sha256"].items():
        assert hashlib.sha256(
            (folder / name).read_bytes()
        ).hexdigest() == expected

    ids_by_split = {}

    for name, expected_count in (
        ("train", 2944),
        ("val", 736),
        ("test", 3669),
    ):
        indices = np.load(
            folder / f"{name}_indices.npy",
            allow_pickle=False,
        )
        labels = np.load(
            folder / f"{name}_labels.npy",
            allow_pickle=False,
        )
        ids = json.loads(
            (folder / f"{name}_ids.json").read_text(
                encoding="utf-8"
            )
        )

        source_name = (
            "test.txt" if name == "test"
            else "trainval.txt"
        )
        source = read_list(annotations / source_name)
        source_ids = list(source)

        assert indices.shape == (expected_count,)
        assert labels.shape == (expected_count,)
        assert len(ids) == len(set(ids)) == expected_count
        assert indices.dtype == np.int64
        assert labels.dtype == np.int64
        assert np.all(indices >= 0)
        assert np.all(indices < len(source_ids))
        assert np.all(np.diff(indices) > 0)
        assert ids == [
            source_ids[int(index)] for index in indices
        ]
        assert np.array_equal(
            labels,
            [source[image_id][0] - 1 for image_id in ids],
        )
        assert set(labels.tolist()) == set(range(37))

        ids_by_split[name] = set(ids)

    assert ids_by_split["train"].isdisjoint(
        ids_by_split["val"]
    )

    trainval_ids = (
        ids_by_split["train"] | ids_by_split["val"]
    )
    assert trainval_ids == set(
        read_list(annotations / "trainval.txt")
    )
    assert trainval_ids.isdisjoint(ids_by_split["test"])
    assert ids_by_split["test"] == set(
        read_list(annotations / "test.txt")
    )
