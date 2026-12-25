import csv
import json

import numpy as np
import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from torchvision import transforms

from src.milestone2.common.data import PROJECT_ROOT, FrozenDataset, make_loader
from src.milestone2.common.engine import classification_scores, seed_everything, train_epoch
from src.milestone2.common.training import fit, tiny_subset_overfit


@pytest.fixture(scope="module", autouse=True)
def cpu_threads():
    original = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(original)


def test_frozen_identity_and_no_overlap():
    previous = set()
    for split in ("train", "val", "test"):
        dataset = FrozenDataset(split)
        ids = [row["image_id"] for row in dataset.records]
        labels = [row["label"] for row in dataset.records]
        indices = [row["official_index"] for row in dataset.records]
        artifacts = PROJECT_ROOT / "splits"
        assert ids == json.loads((artifacts / f"{split}_ids.json").read_bytes())
        assert labels == np.load(artifacts / f"{split}_labels.npy").tolist()
        assert indices == np.load(artifacts / f"{split}_indices.npy").tolist()
        assert set(labels) == set(range(37))
        assert len(ids) == len(set(ids))
        assert previous.isdisjoint(ids)
        previous.update(ids)


def test_transforms_and_batches():
    for split in ("train", "val", "test"):
        loader = make_loader(split, batch_size=2)
        images, labels = next(iter(loader))
        assert images.shape == (2, 3, 224, 224)
        assert images.dtype == torch.float32 and torch.isfinite(images).all()
        assert labels.shape == (2,) and labels.dtype == torch.int64
        dataset = loader.dataset
        assert dataset[0][1] == dataset.records[0]["label"]
        torch.manual_seed(1)
        first, _ = dataset[0]
        torch.manual_seed(2)
        second, _ = dataset[0]
        assert torch.equal(first, second) == (split != "train")
        assert isinstance(loader.sampler, torch.utils.data.RandomSampler) == (split == "train")
        if split != "train":
            assert torch.equal(first, images[0])
            assert not any(isinstance(t, transforms.ColorJitter)
                           for t in dataset.transform.transforms)


def test_metrics_use_all_classes():
    matrix = torch.tensor([[2, 1, 0], [1, 0, 0], [0, 0, 0]])
    assert classification_scores(matrix) == pytest.approx((0.5, 2 / 9))
    with pytest.raises(ValueError, match="empty"):
        classification_scores(torch.zeros(3, 3))


def fake_loader(split):
    dataset = TensorDataset(torch.eye(2).repeat(2, 1), torch.tensor([0, 1, 0, 1]))
    dataset.split = split
    dataset.tiny_size = None
    dataset.class_map = {"1": {"label": 0}, "2": {"label": 1}}
    dataset.manifest_sha256 = "test-fixture"
    dataset.records = [{"image_id": f"{split}-{i}"} for i in range(4)]
    return DataLoader(dataset, batch_size=2, shuffle=split == "train",
                      generator=torch.Generator().manual_seed(21))


def run_fit(path, epochs, *, resume=False, lr=0.1):
    seed_everything(21 if not resume else 999)
    model = nn.Sequential(nn.Dropout(0.25), nn.Linear(2, 2))
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    return fit(model, optimizer, fake_loader("train"), fake_loader("val"), path,
               epochs=epochs, patience=2, device="cpu", num_classes=2, resume=resume)


def test_resume_reproduces_weights_and_logs(tmp_path):
    reference = tmp_path / "reference"
    resumed = tmp_path / "resumed"
    run_fit(reference, 3)
    run_fit(resumed, 1)
    result = run_fit(resumed, 3, resume=True)
    expected = torch.load(reference / "last.pt", weights_only=True)
    actual = torch.load(resumed / "last.pt", weights_only=True)
    for key in expected["model"]:
        assert torch.equal(expected["model"][key], actual["model"][key])
    for key, values in expected["optimizer"]["state"].items():
        for name, value in values.items():
            assert torch.equal(value, actual["optimizer"]["state"][key][name])
    assert actual["selection"] == expected["selection"]
    best = torch.load(result["best_checkpoint"], weights_only=True)
    assert best["epoch"] == actual["selection"][1]
    assert best["val_macro_f1"] == actual["selection"][0]
    report = json.loads((resumed / "history.json").read_bytes())
    assert report["epochs"] == actual["history"]
    with (resumed / "history.csv").open(newline="") as stream:
        assert [int(row["epoch"]) for row in csv.DictReader(stream)] == [1, 2, 3]


def test_val_stopping_and_test_exclusion(tmp_path):
    stopped = run_fit(tmp_path / "stop", 9, lr=0)
    assert stopped["early_stopped"]
    assert len(stopped["history"]) == 3
    assert stopped["best_checkpoint"].name == "best-epoch-1.pt"
    assert len(run_fit(tmp_path / "stop", 12, lr=0, resume=True)["history"]) == 3
    model = nn.Linear(2, 2)
    optimizer = torch.optim.SGD(model.parameters(), lr=1)
    with pytest.raises(ValueError, match="VALIDATION|VAL"):
        fit(model, optimizer, fake_loader("train"), fake_loader("test"), tmp_path,
            epochs=1, num_classes=2)
    for split in ("val", "test"):
        with pytest.raises(ValueError, match="TRAIN"):
            train_epoch(model, fake_loader(split), optimizer, "cpu", 2)
        with pytest.raises(ValueError, match="TRAIN"):
            FrozenDataset(split, tiny_size=2)


def test_overfit_two_real_train_images():
    result = tiny_subset_overfit(
        lambda: nn.Sequential(nn.AdaptiveAvgPool2d((8, 8)), nn.Flatten(), nn.Linear(192, 37)),
        size=2, device="cpu", epochs=20,
    )
    assert result["passed"]
    assert result["history"][-1].accuracy == 1
    train = FrozenDataset("train")
    assert set(result["image_ids"]) <= {row["image_id"] for row in train.records}

