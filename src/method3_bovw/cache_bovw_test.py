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

VOCABULARY_SIZE = 200


def main():
    records = load_split(
        PROJECT_ROOT,
        "test",
    )

    vocabulary = np.load(
        FEATURE_DIRECTORY
        / f"vocabulary_{VOCABULARY_SIZE}.npy",
        allow_pickle=False,
    )

    matrix = open_memmap(
        FEATURE_DIRECTORY
        / f"test_bovw_{VOCABULARY_SIZE}.npy",
        mode="w+",
        dtype=np.float32,
        shape=(
            len(records),
            VOCABULARY_SIZE,
        ),
    )

    labels = np.empty(
        len(records),
        dtype=np.int64,
    )

    counts = np.zeros(
        len(records),
        dtype=np.int64,
    )

    image_ids = []
    started = perf_counter()

    for index, record in enumerate(records):
        image = load_rgb(
            record["image_path"]
        )

        descriptors = extract_sift_descriptors(
            image,
            max_descriptors=None,
        )

        matrix[index] = bovw_histogram(
            descriptors,
            vocabulary,
        )

        labels[index] = record["label"]
        counts[index] = len(descriptors)
        image_ids.append(
            record["image_id"]
        )

        completed = index + 1

        if (
            completed % 100 == 0
            or completed == len(records)
        ):
            print(
                "TEST:",
                f"{completed}/{len(records)}",
                flush=True,
            )

    matrix.flush()

    np.save(
        FEATURE_DIRECTORY
        / "test_bovw_labels.npy",
        labels,
        allow_pickle=False,
    )

    np.save(
        FEATURE_DIRECTORY
        / "test_sift_counts_all.npy",
        counts,
        allow_pickle=False,
    )

    (
        FEATURE_DIRECTORY
        / "test_bovw_ids.json"
    ).write_text(
        json.dumps(
            image_ids,
            indent=2,
        ),
        encoding="utf-8",
    )

    elapsed = perf_counter() - started

    metadata = {
        "split": "test",
        "vocabulary_size": VOCABULARY_SIZE,
        "matrix_shape": [
            len(records),
            VOCABULARY_SIZE,
        ],
        "histogram_normalisation": "L1",
        "images_without_descriptors": int(
            np.sum(counts == 0)
        ),
        "elapsed_seconds": elapsed,
    }

    (
        FEATURE_DIRECTORY
        / "test_bovw_metadata.json"
    ).write_text(
        json.dumps(
            metadata,
            indent=2,
        ),
        encoding="utf-8",
    )

    print()
    print("TEST matrix:", matrix.shape)
    print(
        "Images without descriptors:",
        int(np.sum(counts == 0)),
    )
    print(
        "Elapsed seconds:",
        round(elapsed, 2),
    )


if __name__ == "__main__":
    main()

