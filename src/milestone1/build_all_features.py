import json
from pathlib import Path
from time import perf_counter

import numpy as np
from numpy.lib.format import open_memmap


PROJECT_ROOT = Path(__file__).resolve().parents[2]

FEATURE_ROOT = PROJECT_ROOT / "features"

OUTPUT_DIRECTORY = (
    FEATURE_ROOT / "all_features"
)

SPLITS = ("train", "val", "test")
BOVW_SIZE = 200
ROW_BATCH_SIZE = 256


def load_json(path):
    return json.loads(
        path.read_text(encoding="utf-8")
    )


def source_paths(split):
    handcrafted = (
        FEATURE_ROOT / "handcrafted_final_64"
    )

    bovw = FEATURE_ROOT / "bovw"

    return {
        "handcrafted_matrix": (
            handcrafted
            / f"{split}_handcrafted.npy"
        ),
        "handcrafted_labels": (
            handcrafted
            / f"{split}_labels.npy"
        ),
        "handcrafted_ids": (
            handcrafted
            / f"{split}_ids.json"
        ),
        "transformer_matrix": (
            FEATURE_ROOT
            / f"backbone_{split}.npy"
        ),
        "transformer_labels": (
            FEATURE_ROOT
            / f"backbone_{split}_labels.npy"
        ),
        "transformer_ids": (
            FEATURE_ROOT
            / f"backbone_{split}_ids.json"
        ),
        "bovw_matrix": (
            bovw
            / f"{split}_bovw_{BOVW_SIZE}.npy"
        ),
        "bovw_labels": (
            bovw
            / f"{split}_bovw_labels.npy"
        ),
        "bovw_ids": (
            bovw
            / f"{split}_bovw_ids.json"
        ),
    }


def build_split(split):
    paths = source_paths(split)

    for path in paths.values():
        if not path.is_file():
            raise FileNotFoundError(path)

    handcrafted = np.load(
        paths["handcrafted_matrix"],
        mmap_mode="r",
        allow_pickle=False,
    )

    transformer = np.load(
        paths["transformer_matrix"],
        mmap_mode="r",
        allow_pickle=False,
    )

    bovw = np.load(
        paths["bovw_matrix"],
        mmap_mode="r",
        allow_pickle=False,
    )

    handcrafted_labels = np.load(
        paths["handcrafted_labels"],
        allow_pickle=False,
    )

    transformer_labels = np.load(
        paths["transformer_labels"],
        allow_pickle=False,
    )

    bovw_labels = np.load(
        paths["bovw_labels"],
        allow_pickle=False,
    )

    handcrafted_ids = load_json(
        paths["handcrafted_ids"]
    )

    transformer_ids = load_json(
        paths["transformer_ids"]
    )

    bovw_ids = load_json(
        paths["bovw_ids"]
    )

    row_count = handcrafted.shape[0]

    if not (
        transformer.shape[0] == row_count
        and bovw.shape[0] == row_count
        and len(handcrafted_ids) == row_count
        and handcrafted_ids == transformer_ids
        and handcrafted_ids == bovw_ids
    ):
        raise ValueError(
            f"{split}: feature row identities differ"
        )

    if not (
        np.array_equal(
            handcrafted_labels,
            transformer_labels,
        )
        and np.array_equal(
            handcrafted_labels,
            bovw_labels,
        )
    ):
        raise ValueError(
            f"{split}: labels differ between methods"
        )

    dimensions = {
        "handcrafted": handcrafted.shape[1],
        "transformer": transformer.shape[1],
        "bovw": bovw.shape[1],
    }

    total_dimension = sum(
        dimensions.values()
    )

    output_path = (
        OUTPUT_DIRECTORY
        / f"{split}_all.npy"
    )

    if output_path.exists():
        raise FileExistsError(
            f"Output already exists: {output_path}"
        )

    output = open_memmap(
        output_path,
        mode="w+",
        dtype=np.float64,
        shape=(row_count, total_dimension),
    )

    handcrafted_stop = dimensions[
        "handcrafted"
    ]

    transformer_stop = (
        handcrafted_stop
        + dimensions["transformer"]
    )

    started = perf_counter()

    for start in range(
        0,
        row_count,
        ROW_BATCH_SIZE,
    ):
        stop = min(
            start + ROW_BATCH_SIZE,
            row_count,
        )

        output[
            start:stop,
            :handcrafted_stop,
        ] = handcrafted[start:stop]

        output[
            start:stop,
            handcrafted_stop:transformer_stop,
        ] = transformer[start:stop]

        output[
            start:stop,
            transformer_stop:,
        ] = bovw[start:stop]

    output.flush()

    np.save(
        OUTPUT_DIRECTORY
        / f"{split}_labels.npy",
        handcrafted_labels,
        allow_pickle=False,
    )

    (
        OUTPUT_DIRECTORY
        / f"{split}_ids.json"
    ).write_text(
        json.dumps(
            handcrafted_ids,
            indent=2,
        ),
        encoding="utf-8",
    )

    elapsed = perf_counter() - started

    print(
        split.upper(),
        output.shape,
        "completed in",
        round(elapsed, 2),
        "seconds",
    )

    return {
        "shape": list(output.shape),
        "dtype": str(output.dtype),
        "dimensions": dimensions,
        "column_ranges": {
            "handcrafted": [
                0,
                handcrafted_stop,
            ],
            "transformer": [
                handcrafted_stop,
                transformer_stop,
            ],
            "bovw": [
                transformer_stop,
                total_dimension,
            ],
        },
        "elapsed_seconds": elapsed,
    }


def main():
    OUTPUT_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True,
    )

    metadata = {
        "name": "ALL",
        "order": [
            "handcrafted",
            "transformer",
            "bovw",
        ],
        "bovw_vocabulary_size": BOVW_SIZE,
        "splits": {},
    }

    for split in SPLITS:
        metadata["splits"][split] = (
            build_split(split)
        )

    (
        OUTPUT_DIRECTORY / "metadata.json"
    ).write_text(
        json.dumps(
            metadata,
            indent=2,
        ),
        encoding="utf-8",
    )

    print()
    print(
        "ALL feature matrices saved to:",
        OUTPUT_DIRECTORY,
    )


if __name__ == "__main__":
    main()