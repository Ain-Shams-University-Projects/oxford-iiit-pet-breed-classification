"""Classification inputs backed by the verified Milestone 1 split records."""

import hashlib
import json
from pathlib import Path
import random

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from src.common.data_io import load_rgb, load_split, verify_hash


PROJECT_ROOT = Path(__file__).resolve().parents[3]


def classification_transform(augment=False):
    operations = [transforms.Resize((224, 224))]
    if augment:
        operations += [
            transforms.RandomHorizontalFlip(),
            transforms.RandomAffine(degrees=10, translate=(0.05, 0.05)),
            transforms.ColorJitter(brightness=0.15, contrast=0.15),
        ]
    operations += [
        transforms.ToTensor(),
        transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    ]
    return transforms.Compose(operations)


class FrozenDataset(Dataset):
    def __init__(self, split, project_root=PROJECT_ROOT, *, tiny_size=None, dataset_root=None):
        root = Path(project_root)
        manifest_path = root / "splits/split_manifest.json"
        baseline = json.loads(
            (root / "milestone2/stage00/frozen_m1_baseline.json").read_text(encoding="utf-8")
        )
        hashes = {name.replace(chr(92), "/"): digest for name, digest in baseline["source_sha256"].items()}
        verify_hash(manifest_path, hashes["splits/split_manifest.json"])
        self.manifest_sha256 = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
        self.class_map = json.loads(manifest_path.read_bytes())["class_map"]
        self.split = split
        records = load_split(root, split, dataset_root=dataset_root)
        if tiny_size is not None:
            if split != "train" or not 1 <= tiny_size <= min(64, len(records)):
                raise ValueError("Tiny subsets must contain 1 to 64 TRAIN images")
            # Take one example from each breed before taking further examples.
            by_label = {}
            for record in records:
                by_label.setdefault(record["label"], []).append(record)
            chosen = []
            for offset in range(max(map(len, by_label.values()))):
                chosen.extend(group[offset] for group in by_label.values() if offset < len(group))
                if len(chosen) >= tiny_size:
                    break
            records = sorted(chosen[:tiny_size], key=lambda row: row["official_index"])
        self.records = tuple(records)
        self.tiny_size = tiny_size
        self.transform = classification_transform(split == "train" and tiny_size is None)

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]
        tensor = self.transform(Image.fromarray(load_rgb(record["image_path"])))
        return tensor, record["label"]


def seed_worker(worker_id):
    seed = torch.initial_seed() % 2**32
    random.seed(seed)
    np.random.seed(seed)


def make_loader(split, *, project_root=PROJECT_ROOT, seed=480, batch_size=16,
                workers=0, pin_memory=False, tiny_size=None, dataset_root=None):
    dataset = FrozenDataset(split, project_root, tiny_size=tiny_size, dataset_root=dataset_root)
    generator = torch.Generator().manual_seed(seed + ("train", "val", "test").index(split))
    return DataLoader(
        dataset, batch_size=batch_size, shuffle=split == "train",
        num_workers=workers, pin_memory=pin_memory, generator=generator,
        worker_init_fn=seed_worker,
    )

