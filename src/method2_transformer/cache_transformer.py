import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import torchvision

from src.common.data_io import (
    load_rgb,
    load_split,
)
from src.method2_transformer.transformer_features import (
    BACKBONE_NAME,
    FEATURE_DIM,
    IMAGENET_MEAN,
    IMAGENET_STD,
    INPUT_SIZE,
    WEIGHTS_NAME,
    build_frozen_swin_t,
    transformer_feature_batch,
)


PROJECT_ROOT = Path(".")
OUTPUT_DIRECTORY = Path("features")
BATCH_SIZE = 16
DEVICE = "cpu"


def output_paths(split):
    prefix = OUTPUT_DIRECTORY / f"backbone_{split}"

    return {
        "features": Path(f"{prefix}.npy"),
        "labels": Path(f"{prefix}_labels.npy"),
        "ids": Path(f"{prefix}_ids.json"),
        "metadata": Path(f"{prefix}_metadata.json"),
    }


def check_outputs(paths, overwrite):
    existing = [
        path
        for path in paths.values()
        if path.exists()
    ]

    if existing and not overwrite:
        names = ", ".join(
            str(path) for path in existing
        )

        raise FileExistsError(
            "Output files already exist: "
            f"{names}. Use --overwrite "
            "only if extraction must be repeated."
        )


def extract_split(split, model):
    records = load_split(
        PROJECT_ROOT,
        split,
    )

    count = len(records)

    matrix = np.empty(
        (count, FEATURE_DIM),
        dtype=np.float32,
    )

    labels = np.array(
        [
            record["label"]
            for record in records
        ],
        dtype=np.int64,
    )

    image_ids = [
        record["image_id"]
        for record in records
    ]

    start_time = perf_counter()

    for start in range(
        0,
        count,
        BATCH_SIZE,
    ):
        end = min(
            start + BATCH_SIZE,
            count,
        )

        batch_records = records[start:end]

        images = [
            load_rgb(record["image_path"])
            for record in batch_records
        ]

        matrix[start:end] = (
            transformer_feature_batch(
                images,
                model,
                device=DEVICE,
            )
        )

        print(
            f"\r{split.upper()}: "
            f"{end}/{count}",
            end="",
            flush=True,
        )

    print()

    elapsed_seconds = (
        perf_counter() - start_time
    )

    if matrix.shape != (
        count,
        FEATURE_DIM,
    ):
        raise ValueError(
            "Unexpected cached matrix shape"
        )

    if not np.isfinite(matrix).all():
        raise ValueError(
            "Cached matrix contains invalid values"
        )

    return {
        "matrix": matrix,
        "labels": labels,
        "image_ids": image_ids,
        "elapsed_seconds": elapsed_seconds,
    }


def save_split(
    split,
    extracted,
    paths,
):
    OUTPUT_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True,
    )

    np.save(
        paths["features"],
        extracted["matrix"],
        allow_pickle=False,
    )

    np.save(
        paths["labels"],
        extracted["labels"],
        allow_pickle=False,
    )

    paths["ids"].write_text(
        json.dumps(
            extracted["image_ids"],
            indent=2,
        ),
        encoding="utf-8",
    )

    metadata = {
        "schema_version": 1,
        "split": split,
        "sample_count": len(
            extracted["image_ids"]
        ),
        "feature_count": FEATURE_DIM,
        "matrix_shape": list(
            extracted["matrix"].shape
        ),
        "matrix_dtype": str(
            extracted["matrix"].dtype
        ),
        "label_dtype": str(
            extracted["labels"].dtype
        ),
        "network": BACKBONE_NAME,
        "weights": WEIGHTS_NAME,
        "frozen": True,
        "classification_head": "removed",
        "training": False,
        "fine_tuning": False,
        "input_size": [
            INPUT_SIZE,
            INPUT_SIZE,
        ],
        "input_layout": "NCHW",
        "imagenet_mean": (
            IMAGENET_MEAN.tolist()
        ),
        "imagenet_std": (
            IMAGENET_STD.tolist()
        ),
        "batch_size": BATCH_SIZE,
        "device": DEVICE,
        "elapsed_seconds": (
            extracted["elapsed_seconds"]
        ),
        "seconds_per_image": (
            extracted["elapsed_seconds"]
            / len(extracted["image_ids"])
        ),
        "torch_version": torch.__version__,
        "torchvision_version": (
            torchvision.__version__
        ),
        "files": {
            key: str(path)
            for key, path in paths.items()
            if key != "metadata"
        },
    }

    paths["metadata"].write_text(
        json.dumps(
            metadata,
            indent=2,
        ),
        encoding="utf-8",
    )


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--split",
        required=True,
        choices=(
            "train",
            "val",
            "test",
        ),
    )

    parser.add_argument(
        "--overwrite",
        action="store_true",
    )

    return parser.parse_args()


def main():
    args = parse_args()
    paths = output_paths(args.split)

    check_outputs(
        paths,
        args.overwrite,
    )

    print("Split:", args.split)
    print("Batch size:", BATCH_SIZE)
    print("Device:", DEVICE)
    print("Loading pretrained Swin-Tiny...")

    model = build_frozen_swin_t()

    extracted = extract_split(
        args.split,
        model,
    )

    save_split(
        args.split,
        extracted,
        paths,
    )

    print("Saved matrix:", paths["features"])
    print(
        "Matrix shape:",
        extracted["matrix"].shape,
    )
    print(
        "Elapsed seconds:",
        round(
            extracted["elapsed_seconds"],
            2,
        ),
    )


if __name__ == "__main__":
    main()
