import argparse
import json
from pathlib import Path

import numpy as np

from src.method2_transformer.cache_transformer import (
    output_paths,
)
from src.common.data_io import (
    load_rgb,
    load_split,
)
from src.method2_transformer.transformer_features import (
    FEATURE_DIM,
    build_frozen_swin_t,
    transformer_features,
)


PROJECT_ROOT = Path(".")


def validate_cache(split):
    paths = output_paths(split)

    for name, path in paths.items():
        if not path.exists():
            raise FileNotFoundError(
                f"Missing {name} file: {path}"
            )

    records = load_split(
        PROJECT_ROOT,
        split,
    )

    expected_count = len(records)

    matrix = np.load(
        paths["features"],
        allow_pickle=False,
    )

    labels = np.load(
        paths["labels"],
        allow_pickle=False,
    )

    image_ids = json.loads(
        paths["ids"].read_text(
            encoding="utf-8"
        )
    )

    metadata = json.loads(
        paths["metadata"].read_text(
            encoding="utf-8"
        )
    )

    expected_ids = [
        record["image_id"]
        for record in records
    ]

    expected_labels = np.array(
        [
            record["label"]
            for record in records
        ],
        dtype=np.int64,
    )

    if matrix.shape != (
        expected_count,
        FEATURE_DIM,
    ):
        raise ValueError(
            "Invalid feature matrix shape: "
            f"{matrix.shape}"
        )

    if matrix.dtype != np.float32:
        raise ValueError(
            "Feature matrix must be float32"
        )

    if not np.isfinite(matrix).all():
        raise ValueError(
            "Feature matrix contains "
            "NaN or infinity"
        )

    if labels.shape != (expected_count,):
        raise ValueError(
            "Invalid label shape"
        )

    if labels.dtype != np.int64:
        raise ValueError(
            "Labels must be int64"
        )

    if not np.array_equal(
        labels,
        expected_labels,
    ):
        raise ValueError(
            "Cached labels do not match "
            "the frozen split"
        )

    if image_ids != expected_ids:
        raise ValueError(
            "Cached IDs do not match "
            "the frozen split order"
        )

    if metadata["split"] != split:
        raise ValueError(
            "Metadata split is incorrect"
        )

    if metadata["sample_count"] != expected_count:
        raise ValueError(
            "Metadata sample count is incorrect"
        )

    if metadata["feature_count"] != FEATURE_DIM:
        raise ValueError(
            "Metadata feature count is incorrect"
        )

    if metadata["matrix_shape"] != list(
        matrix.shape
    ):
        raise ValueError(
            "Metadata matrix shape is incorrect"
        )

    print("Basic cache checks passed.")
    print("Recomputing the first vector...")

    first_image = load_rgb(
        records[0]["image_path"]
    )

    model = build_frozen_swin_t()

    recomputed = transformer_features(
        first_image,
        model,
    )

    if not np.allclose(
        matrix[0],
        recomputed,
        rtol=1e-5,
        atol=5e-6,
    ):
        maximum_difference = np.max(
            np.abs(matrix[0] - recomputed)
        )

        raise ValueError(
            "First cached vector does not "
            "match recomputation. "
            f"Maximum difference: "
            f"{maximum_difference}"
        )

    print("Recomputed vector matches cache.")
    print("Split:", split)
    print("Matrix shape:", matrix.shape)
    print("Matrix dtype:", matrix.dtype)
    print("Labels shape:", labels.shape)
    print("First ID:", image_ids[0])
    print("Validation successful.")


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

    return parser.parse_args()


def main():
    args = parse_args()

    validate_cache(args.split)


if __name__ == "__main__":
    main()
