import argparse
import hashlib
import json
import platform
import sys
from importlib.metadata import version
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split

from src.common.audit_dataset import read_list


SEED = 480
VAL_FRACTION = 0.20


def split_trainval(labels, seed=SEED, val_fraction=VAL_FRACTION):
    """Return sorted indices into the official trainval list."""
    labels = np.asarray(labels)

    if (
        labels.ndim != 1
        or not np.issubdtype(labels.dtype, np.integer)
        or set(labels.tolist()) != set(range(37))
    ):
        raise ValueError(
            "Expected a 1-D integer array containing labels 0-36"
        )

    indices = np.arange(len(labels), dtype=np.int64)

    train, val = train_test_split(
        indices,
        test_size=val_fraction,
        random_state=seed,
        shuffle=True,
        stratify=labels,
    )

    train, val = np.sort(train), np.sort(val)

    if (
        np.intersect1d(train, val).size
        or not np.array_equal(
            np.sort(np.concatenate([train, val])),
            indices,
        )
        or set(labels[train].tolist()) != set(range(37))
        or set(labels[val].tolist()) != set(range(37))
    ):
        raise ValueError(
            "Split coverage or disjointness check failed"
        )

    return train, val


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def make_splits(audit_path, output, *, dataset_root=None):
    from src.common.paths import resolve_dataset_root

    audit_path = audit_path.resolve(strict=True)
    output = output.resolve()

    audit = json.loads(
        audit_path.read_text(encoding="utf-8")
    )

    if audit.get("passed") is not True or audit.get("errors"):
        raise ValueError("A passing dataset audit is required")

    root = resolve_dataset_root(Path(__file__).resolve().parents[2], dataset_root)

    if output == root or root in output.parents:
        raise ValueError(
            "Save splits outside the dataset directory"
        )

    if output.exists() and (
        not output.is_dir() or any(output.iterdir())
    ):
        raise ValueError(
            "Output directory is not empty; "
            "existing splits were not changed"
        )

    annotation_dir = root / "annotations"

    for name, expected in audit["annotation_sha256"].items():
        if sha256(annotation_dir / name) != expected:
            raise ValueError(
                f"{name} changed since the audit; "
                "investigate first"
            )

    trainval = read_list(annotation_dir / "trainval.txt")
    test = read_list(annotation_dir / "test.txt")

    if len(trainval) != 3680 or len(test) != 3669:
        raise ValueError("Unexpected official partition sizes")

    if set(trainval) & set(test):
        raise ValueError("Official trainval/test IDs overlap")

    trainval_ids = list(trainval)
    test_ids = list(test)

    labels = np.array(
        [row[0] - 1 for row in trainval.values()],
        dtype=np.int64,
    )

    train_indices, val_indices = split_trainval(labels)

    indices_by_split = {
        "train": train_indices,
        "val": val_indices,
        "test": np.arange(len(test), dtype=np.int64),
    }

    source_ids = {
        "train": trainval_ids,
        "val": trainval_ids,
        "test": test_ids,
    }

    source_labels = {
        "train": labels,
        "val": labels,
        "test": np.array(
            [row[0] - 1 for row in test.values()],
            dtype=np.int64,
        ),
    }

    manifest = {
        "schema_version": 1,
        "seed": SEED,
        "val_fraction_of_trainval": VAL_FRACTION,
        "index_convention": (
            "Zero-based row positions "
            "in the specified official list"
        ),
        "row_order": (
            "Ascending official-list index "
            "within each saved split"
        ),
        "dataset_root": str(root),
        "audit_sha256": sha256(audit_path),
        "annotation_sha256": audit["annotation_sha256"],
        "class_map": audit["class_map"],
        "annotation_warnings": audit["warnings"],
        "environment": {
            "python": platform.python_version(),
            "python_executable": sys.executable,
            "platform": platform.platform(),
            "numpy": version("numpy"),
            "scikit-learn": version("scikit-learn"),
        },
        "splits": {},
        "artifact_sha256": {},
    }

    output.mkdir(parents=True, exist_ok=True)

    for name, indices in indices_by_split.items():
        ids = [
            source_ids[name][int(index)]
            for index in indices
        ]
        targets = source_labels[name][indices]

        np.save(
            output / f"{name}_indices.npy",
            indices,
            allow_pickle=False,
        )
        np.save(
            output / f"{name}_labels.npy",
            targets,
            allow_pickle=False,
        )

        (output / f"{name}_ids.json").write_text(
            json.dumps(ids, indent=2) + "\n",
            encoding="utf-8",
        )

        manifest["splits"][name] = {
            "count": len(ids),
            "source_list": (
                "test.txt" if name == "test"
                else "trainval.txt"
            ),
            "per_class_counts": np.bincount(
                targets, minlength=37
            ).tolist(),
        }

        for suffix in (
            "indices.npy",
            "labels.npy",
            "ids.json",
        ):
            filename = f"{name}_{suffix}"
            manifest["artifact_sha256"][filename] = sha256(
                output / filename
            )

        print(
            f"{name.upper()}: {len(ids)} samples, "
            f"{len(set(targets.tolist()))} breeds"
        )

    (output / "split_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n",
        encoding="utf-8",
    )

    print("Saved splits to:", output)
    print("SPLITS CREATED")


def main():
    parser = argparse.ArgumentParser(
        description="Freeze the project data splits."
    )
    parser.add_argument(
        "--audit", type=Path, required=True
    )
    parser.add_argument(
        "--output-dir", type=Path, required=True
    )
    parser.add_argument("--dataset-root", type=Path, help="Override OXFORD_PET_DATA_ROOT")
    args = parser.parse_args()

    try:
        make_splits(args.audit, args.output_dir, dataset_root=args.dataset_root)
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
