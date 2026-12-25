import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

from src.common.audit_dataset import read_list
from src.common.paths import require_file, resolve_dataset_root


def verify_hash(path, expected):
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    if actual != expected:
        raise ValueError(
            f"File changed since it was recorded: {path}"
        )


def load_split(project_root, split, *, dataset_root=None):
    """Return metadata records in the frozen split order."""
    if split not in {"train", "val", "test"}:
        raise ValueError(
            "split must be 'train', 'val', or 'test'"
        )

    project_root = Path(project_root)
    split_dir = project_root / "splits"

    manifest = json.loads(
        (split_dir / "split_manifest.json").read_text(
            encoding="utf-8"
        )
    )

    # The manifest path is historical provenance and is deliberately ignored.
    dataset_root = resolve_dataset_root(project_root, dataset_root)
    annotations = dataset_root / "annotations"

    verify_hash(
        project_root / "results" / "data_audit.json",
        manifest["audit_sha256"],
    )

    for name, expected in manifest["annotation_sha256"].items():
        path = require_file(annotations / name, "dataset annotation",
                            "Restore the original Oxford-IIIT Pet annotations")
        verify_hash(path, expected)

    for suffix in ("indices.npy", "labels.npy", "ids.json"):
        name = f"{split}_{suffix}"
        verify_hash(
            split_dir / name,
            manifest["artifact_sha256"][name],
        )

    ids = json.loads(
        (split_dir / f"{split}_ids.json").read_text(
            encoding="utf-8"
        )
    )
    indices = np.load(
        split_dir / f"{split}_indices.npy",
        allow_pickle=False,
    )
    labels = np.load(
        split_dir / f"{split}_labels.npy",
        allow_pickle=False,
    )

    count = manifest["splits"][split]["count"]

    if (
        indices.shape != (count,)
        or labels.shape != (count,)
        or len(ids) != count
        or indices.dtype != np.int64
        or labels.dtype != np.int64
    ):
        raise ValueError(
            "Unexpected split shapes, lengths, or dtypes"
        )

    source_name = (
        "test.txt" if split == "test"
        else "trainval.txt"
    )
    source = read_list(annotations / source_name)
    source_ids = list(source)

    if (
        np.any(indices < 0)
        or np.any(indices >= len(source_ids))
        or np.any(np.diff(indices) <= 0)
    ):
        raise ValueError(
            "Split indices are out of range "
            "or not strictly increasing"
        )

    if ids != [
        source_ids[int(index)] for index in indices
    ]:
        raise ValueError(
            "Saved image IDs do not match "
            "the official-list indices"
        )

    if labels.tolist() != [
        source[image_id][0] - 1 for image_id in ids
    ]:
        raise ValueError(
            "Saved labels do not match "
            "the official metadata"
        )

    return [
        {
            "image_id": image_id,
            "label": int(label),
            "official_index": int(index),
            "image_path": (
                dataset_root / "images" / f"{image_id}.jpg"
            ),
            "trimap_path": (
                annotations / "trimaps" / f"{image_id}.png"
            ),
        }
        for image_id, label, index in zip(
            ids, labels, indices
        )
    ]


def load_rgb(path):
    """Return a fresh uint8 RGB array: (height, width, 3)."""
    with Image.open(require_file(path, "dataset image", "Restore the original images archive")) as image:
        return np.array(
            image.convert("RGB"),
            dtype=np.uint8,
        )


def load_trimap(path):
    """Preserve raw annotation IDs, including background-only masks."""
    with Image.open(require_file(path, "dataset trimap", "Restore the original annotations archive")) as mask:
        values = np.array(mask)

    if (
        values.ndim != 2
        or not np.issubdtype(values.dtype, np.integer)
        or not np.all(np.isin(values, [1, 2, 3]))
    ):
        raise ValueError(f"Invalid raw trimap: {path}")

    return values.astype(np.uint8, copy=False)


def load_sample(record, with_trimap=False):
    """Load one sample without resizing, normalization, or EXIF rotation."""
    sample = dict(record)
    sample["image"] = load_rgb(record["image_path"])

    if with_trimap:
        sample["trimap"] = load_trimap(
            record["trimap_path"]
        )

        if (
            sample["image"].shape[:2]
            != sample["trimap"].shape
        ):
            raise ValueError(
                "Image/trimap size mismatch: "
                f"{record['image_id']}"
            )

    return sample
