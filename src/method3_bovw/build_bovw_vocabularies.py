import json
from pathlib import Path
from time import perf_counter

import numpy as np
from sklearn.cluster import MiniBatchKMeans


FEATURE_DIRECTORY = Path(
    "features/bovw"
)

VOCABULARY_SIZES = (100, 200, 500)
RANDOM_STATE = 42
BATCH_SIZE = 4096


def load_valid_descriptors():
    cache = np.load(
        FEATURE_DIRECTORY
        / "train_sift_descriptors.npy",
        mmap_mode="r",
        allow_pickle=False,
    )

    counts = np.load(
        FEATURE_DIRECTORY
        / "train_sift_counts.npy",
        allow_pickle=False,
    )

    total = int(counts.sum())

    descriptors = np.empty(
        (total, cache.shape[2]),
        dtype=np.float32,
    )

    start = 0

    for image_index, count in enumerate(counts):
        count = int(count)
        stop = start + count

        descriptors[start:stop] = cache[
            image_index,
            :count,
        ]

        start = stop

    return descriptors


def main():
    print("Loading valid TRAIN descriptors...")

    descriptors = load_valid_descriptors()

    print(
        "Training descriptor matrix:",
        descriptors.shape,
    )

    metadata = {
        "algorithm": "MiniBatchKMeans",
        "random_state": RANDOM_STATE,
        "batch_size": BATCH_SIZE,
        "training_descriptor_count": (
            len(descriptors)
        ),
        "descriptor_dimension": (
            descriptors.shape[1]
        ),
        "vocabularies": {},
    }

    for vocabulary_size in VOCABULARY_SIZES:
        print()
        print(
            "Building vocabulary:",
            vocabulary_size,
            flush=True,
        )

        model = MiniBatchKMeans(
            n_clusters=vocabulary_size,
            batch_size=BATCH_SIZE,
            random_state=RANDOM_STATE,
            n_init=3,
            max_iter=100,
            reassignment_ratio=0.01,
            verbose=0,
        )

        started = perf_counter()

        model.fit(descriptors)

        elapsed = perf_counter() - started

        centers = model.cluster_centers_.astype(
            np.float32,
            copy=False,
        )

        output_path = (
            FEATURE_DIRECTORY
            / f"vocabulary_{vocabulary_size}.npy"
        )

        np.save(
            output_path,
            centers,
            allow_pickle=False,
        )

        metadata["vocabularies"][
            str(vocabulary_size)
        ] = {
            "shape": list(centers.shape),
            "dtype": str(centers.dtype),
            "inertia": float(model.inertia_),
            "elapsed_seconds": elapsed,
        }

        print(
            "Saved:",
            output_path,
        )
        print(
            "Shape:",
            centers.shape,
        )
        print(
            "Elapsed seconds:",
            round(elapsed, 2),
        )

    (
        FEATURE_DIRECTORY
        / "vocabulary_metadata.json"
    ).write_text(
        json.dumps(
            metadata,
            indent=2,
        ),
        encoding="utf-8",
    )

    print()
    print("All vocabularies complete.")


if __name__ == "__main__":
    main()
