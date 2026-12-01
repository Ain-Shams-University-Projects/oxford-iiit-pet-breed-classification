import json
from pathlib import Path
from time import perf_counter

import numpy as np
from numpy.lib.format import open_memmap

from src.method3_bovw.bovw_features import bovw_histogram
from src.common.data_io import load_rgb, load_split
from src.method3_bovw.sift_features import (
    extract_sift_descriptors,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]

FEATURE_DIRECTORY = Path(
    "features/bovw"
)

VOCABULARY_SIZES = (100, 200, 500)


def extract_split(split):
    records = load_split(
        PROJECT_ROOT,
        split,
    )

    vocabularies = {
        size: np.load(
            FEATURE_DIRECTORY
            / f"vocabulary_{size}.npy",
            allow_pickle=False,
        )
        for size in VOCABULARY_SIZES
    }

    matrices = {
        size: open_memmap(
            FEATURE_DIRECTORY
            / f"{split}_bovw_{size}.npy",
            mode="w+",
            dtype=np.float32,
            shape=(len(records), size),
        )
        for size in VOCABULARY_SIZES
    }

    labels = np.empty(
        len(records),
        dtype=np.int64,
    )

    image_ids = []
    descriptor_counts = np.zeros(
        len(records),
        dtype=np.int64,
    )

    started = perf_counter()

    for index, record in enumerate(records):
        image = load_rgb(
            record["image_path"]
        )

        # Use every SIFT descriptor when representing
        # an image. The 200 limit was only for K-means.
        descriptors = extract_sift_descriptors(
            image,
            max_descriptors=None,
        )

        descriptor_counts[index] = len(
            descriptors
        )

        for size in VOCABULARY_SIZES:
            matrices[size][index] = (
                bovw_histogram(
                    descriptors,
                    vocabularies[size],
                )
            )

        labels[index] = record["label"]
        image_ids.append(
            record["image_id"]
        )

        completed = index + 1

        if (
            completed % 100 == 0
            or completed == len(records)
        ):
            print(
                split.upper(),
                f"{completed}/{len(records)}",
                flush=True,
            )

    for matrix in matrices.values():
        matrix.flush()

    np.save(
        FEATURE_DIRECTORY
        / f"{split}_bovw_labels.npy",
        labels,
        allow_pickle=False,
    )

    np.save(
        FEATURE_DIRECTORY
        / f"{split}_sift_counts_all.npy",
        descriptor_counts,
        allow_pickle=False,
    )

    (
        FEATURE_DIRECTORY
        / f"{split}_bovw_ids.json"
    ).write_text(
        json.dumps(
            image_ids,
            indent=2,
        ),
        encoding="utf-8",
    )

    elapsed = perf_counter() - started

    metadata = {
        "split": split,
        "image_count": len(records),
        "vocabulary_sizes": list(
            VOCABULARY_SIZES
        ),
        "matrix_shapes": {
            str(size): [
                len(records),
                size,
            ]
            for size in VOCABULARY_SIZES
        },
        "histogram_normalisation": "L1",
        "assignment": (
            "nearest visual word by squared Euclidean distance"
        ),
        "total_image_descriptors": int(
            descriptor_counts.sum()
        ),
        "images_without_descriptors": int(
            np.sum(descriptor_counts == 0)
        ),
        "elapsed_seconds": elapsed,
    }

    (
        FEATURE_DIRECTORY
        / f"{split}_bovw_metadata.json"
    ).write_text(
        json.dumps(
            metadata,
            indent=2,
        ),
        encoding="utf-8",
    )

    print(
        split.upper(),
        "complete in",
        round(elapsed, 2),
        "seconds",
    )


def main():
    extract_split("train")
    extract_split("val")

    print()
    print("TRAIN and VAL BoVW caches complete.")


if __name__ == "__main__":
    main()

