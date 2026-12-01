import json
from pathlib import Path
from time import perf_counter

import numpy as np
from numpy.lib.format import open_memmap

from src.common.data_io import load_rgb, load_split
from src.method3_bovw.sift_features import (
    SIFT_DIMENSION,
    extract_sift_descriptors,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]

OUTPUT_DIRECTORY = Path(
    "features/bovw"
)

MAX_DESCRIPTORS = 200


def main():
    records = load_split(
        PROJECT_ROOT,
        "train",
    )

    OUTPUT_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True,
    )

    descriptor_path = (
        OUTPUT_DIRECTORY
        / "train_sift_descriptors.npy"
    )

    descriptors = open_memmap(
        descriptor_path,
        mode="w+",
        dtype=np.float32,
        shape=(
            len(records),
            MAX_DESCRIPTORS,
            SIFT_DIMENSION,
        ),
    )

    descriptors[:] = 0.0

    counts = np.zeros(
        len(records),
        dtype=np.int64,
    )

    labels = np.empty(
        len(records),
        dtype=np.int64,
    )

    image_ids = []

    started = perf_counter()

    for index, record in enumerate(records):
        image = load_rgb(
            record["image_path"]
        )

        image_descriptors = (
            extract_sift_descriptors(
                image,
                max_descriptors=MAX_DESCRIPTORS,
            )
        )

        count = len(image_descriptors)

        descriptors[
            index,
            :count,
        ] = image_descriptors

        counts[index] = count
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
                "TRAIN:",
                f"{completed}/{len(records)}",
                flush=True,
            )

    descriptors.flush()

    np.save(
        OUTPUT_DIRECTORY
        / "train_sift_counts.npy",
        counts,
        allow_pickle=False,
    )

    np.save(
        OUTPUT_DIRECTORY
        / "train_labels.npy",
        labels,
        allow_pickle=False,
    )

    (
        OUTPUT_DIRECTORY
        / "train_ids.json"
    ).write_text(
        json.dumps(
            image_ids,
            indent=2,
        ),
        encoding="utf-8",
    )

    elapsed = perf_counter() - started

    metadata = {
        "split": "train",
        "image_size": 224,
        "descriptor": "OpenCV SIFT",
        "descriptor_dimension": SIFT_DIMENSION,
        "maximum_per_image": MAX_DESCRIPTORS,
        "image_count": len(records),
        "total_valid_descriptors": int(
            counts.sum()
        ),
        "images_without_descriptors": int(
            np.sum(counts == 0)
        ),
        "elapsed_seconds": elapsed,
    }

    (
        OUTPUT_DIRECTORY
        / "train_sift_metadata.json"
    ).write_text(
        json.dumps(
            metadata,
            indent=2,
        ),
        encoding="utf-8",
    )

    print()
    print(
        "Descriptor cache:",
        descriptors.shape,
    )
    print(
        "Total valid descriptors:",
        int(counts.sum()),
    )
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

