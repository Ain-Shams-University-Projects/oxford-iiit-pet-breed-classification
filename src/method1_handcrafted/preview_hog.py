import csv
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
import numpy as np

from src.common.data_io import load_sample, load_split
from src.method1_handcrafted.hog_cells import (
    CELL_SIZE,
    ORIENTATION_BINS,
    BIN_WIDTH_DEGREES,
    gradient_magnitude_orientation,
)
from src.method1_handcrafted.hog_dictionary import hog_feature_dictionary
from src.method1_handcrafted.hog_features import (
    BLOCK_SIZE,
    POOL_GRID,
    hog_blocks,
    pool_hog_blocks,
)
from src.preprocessing.pipeline import load_experiments, preprocess_image


def sha256(path):
    return hashlib.sha256(
        Path(path).read_bytes()
    ).hexdigest()


def normalized_cell_votes(blocks):
    """Average each cell's normalized votes across its blocks.

    This is a display summary, not a replacement descriptor.
    """
    block_rows, block_columns, _ = blocks.shape

    local = blocks.reshape(
        block_rows,
        block_columns,
        BLOCK_SIZE,
        BLOCK_SIZE,
        ORIENTATION_BINS,
    )

    shape = (
        block_rows + BLOCK_SIZE - 1,
        block_columns + BLOCK_SIZE - 1,
    )

    votes = np.zeros(
        (*shape, ORIENTATION_BINS),
        dtype=np.float64,
    )
    counts = np.zeros(
        (*shape, 1),
        dtype=np.float64,
    )

    for cell_row in range(BLOCK_SIZE):
        for cell_column in range(BLOCK_SIZE):
            rows = slice(
                cell_row,
                cell_row + block_rows,
            )
            columns = slice(
                cell_column,
                cell_column + block_columns,
            )

            votes[rows, columns] += local[
                :, :, cell_row, cell_column, :
            ]
            counts[rows, columns] += 1

    return votes / counts


def draw_hog_overlay(axis, image, votes, maximum):
    axis.imshow(
        image / 255.0,
        interpolation="nearest",
    )

    segments = []

    for row in range(votes.shape[0]):
        for column in range(votes.shape[1]):
            center_x = (
                column * CELL_SIZE
                + (CELL_SIZE - 1) / 2
            )
            center_y = (
                row * CELL_SIZE
                + (CELL_SIZE - 1) / 2
            )

            for bin_index in range(ORIENTATION_BINS):
                angle = np.deg2rad(
                    bin_index * BIN_WIDTH_DEGREES
                )

                half_length = (
                    3.5
                    * votes[row, column, bin_index]
                    / maximum
                )

                dx = half_length * np.cos(angle)
                dy = half_length * np.sin(angle)

                segments.append([
                    [center_x - dx, center_y - dy],
                    [center_x + dx, center_y + dy],
                ])

    axis.add_collection(
        LineCollection(
            segments,
            colors="cyan",
            linewidths=0.9,
        )
    )

    axis.axis("off")


def make_preview(project_root):
    project_root = Path(project_root)

    config_path = (
        project_root / "configs" / "preprocessing.json"
    )
    colour_path = (
        project_root / "results" / "colour"
        / "colour_examples_metadata.json"
    )
    manifest_path = (
        project_root / "splits" / "split_manifest.json"
    )

    colour = json.loads(
        colour_path.read_text(encoding="utf-8")
    )

    configurations = load_experiments(config_path)

    config = next(
        item for item in configurations
        if item["name"] == colour["configuration"]["name"]
    )

    if config != colour["configuration"]:
        raise ValueError(
            "HOG and colour preview configurations differ"
        )

    train = {
        record["image_id"]: record
        for record in load_split(project_root, "train")
    }

    choices = colour["examples"]

    if (
        len(choices) != 3
        or len({item["image_id"] for item in choices}) != 3
    ):
        raise ValueError(
            "Expected three distinct colour-preview images"
        )

    dictionaries = {}
    dictionary_paths = {}

    for pooled in (False, True):
        expected = hog_feature_dictionary(
            config,
            pooled=pooled,
        )
        subgroup = expected["feature_set"]

        path = (
            project_root / "features"
            / f"{subgroup}_dictionary_{config['name']}.json"
        )

        saved = json.loads(
            path.read_text(encoding="utf-8")
        )

        if saved != expected:
            raise ValueError(
                f"Saved dictionary differs from current code: {path}"
            )

        dictionaries[subgroup] = saved
        dictionary_paths[subgroup] = path

    examples = []

    for choice in choices:
        image_id = choice["image_id"]

        if image_id not in train:
            raise ValueError(
                f"Preview image is not in TRAIN: {image_id}"
            )

        record = train[image_id]
        source_hash = sha256(record["image_path"])

        if (
            record["label"] != choice["label"]
            or source_hash != choice["source_sha256"]
        ):
            raise ValueError(
                f"Preview image or label changed: {image_id}"
            )

        image = preprocess_image(
            load_sample(record)["image"],
            config,
        )

        magnitude, _ = (
            gradient_magnitude_orientation(image)
        )
        blocks = hog_blocks(image)

        full = blocks.ravel()
        pooled = pool_hog_blocks(blocks)

        for subgroup, vector in (
            ("hog", full),
            ("pooled_hog", pooled),
        ):
            if (
                vector.shape
                != (dictionaries[subgroup]["feature_count"],)
                or not np.isfinite(vector).all()
            ):
                raise ValueError(
                    f"Invalid {subgroup} vector: {image_id}"
                )

        pooled_summary = pooled.reshape(
            POOL_GRID * POOL_GRID,
            BLOCK_SIZE * BLOCK_SIZE,
            ORIENTATION_BINS,
        ).mean(axis=1)

        examples.append({
            "identity": {
                **choice,
                "source_sha256": source_hash,
                "full_dimension": int(full.size),
                "pooled_dimension": int(pooled.size),
                "block_grid_shape": list(blocks.shape),
            },
            "image": image,
            "magnitude": magnitude,
            "votes": normalized_cell_votes(blocks),
            "pooled_summary": pooled_summary,
            "hog": full,
            "pooled_hog": pooled,
        })

    output = project_root / "results" / "hog"
    output.mkdir(parents=True, exist_ok=True)

    for subgroup in ("hog", "pooled_hog"):
        names = [
            column["name"]
            for column in dictionaries[subgroup]["columns"]
        ]

        path = output / f"{subgroup}_examples.csv"

        with path.open(
            "w", newline="", encoding="utf-8"
        ) as stream:
            writer = csv.writer(stream)

            writer.writerow([
                "image_id", "label", "breed", "species",
                *names,
            ])

            for example in examples:
                identity = example["identity"]

                writer.writerow([
                    identity["image_id"],
                    identity["label"],
                    identity["breed"],
                    identity["species"],
                    *example[subgroup].tolist(),
                ])

    magnitude_max = max(
        float(example["magnitude"].max())
        for example in examples
    )
    vote_max = max(
        float(example["votes"].max())
        for example in examples
    )
    pooled_max = max(
        float(example["pooled_summary"].max())
        for example in examples
    )

    # Keep valid plotting scales even for all-zero examples.
    magnitude_max = max(magnitude_max, 1e-12)
    vote_max = max(vote_max, 1e-12)
    pooled_max = max(pooled_max, 1e-12)

    fig, axes = plt.subplots(
        3,
        4,
        figsize=(17, 12),
        layout="constrained",
    )

    for row, example in enumerate(examples):
        axes[row, 0].imshow(
            example["image"] / 255.0,
            interpolation="nearest",
        )
        axes[row, 0].set_title(
            example["identity"]["image_id"]
        )
        axes[row, 0].axis("off")

        magnitude_artist = axes[row, 1].imshow(
            example["magnitude"],
            cmap="magma",
            vmin=0,
            vmax=magnitude_max,
            interpolation="nearest",
        )
        axes[row, 1].set_title("Gradient magnitude")
        axes[row, 1].axis("off")

        draw_hog_overlay(
            axes[row, 2],
            example["image"],
            example["votes"],
            vote_max,
        )
        axes[row, 2].set_title(
            "Normalized HOG: cell-vote summary"
        )

        pooled_artist = axes[row, 3].imshow(
            example["pooled_summary"],
            cmap="viridis",
            vmin=0,
            vmax=pooled_max,
            aspect="auto",
            interpolation="nearest",
        )

        axes[row, 3].set_title(
            "Pooled HOG: orientation summary"
        )
        axes[row, 3].set_xlabel(
            "Orientation-bin center (degrees)"
        )
        axes[row, 3].set_ylabel(
            "Region index: row-major"
        )
        axes[row, 3].set_xticks(
            np.arange(ORIENTATION_BINS),
            [
                str(int(index * BIN_WIDTH_DEGREES))
                for index in range(ORIENTATION_BINS)
            ],
        )
        axes[row, 3].set_yticks(
            [0, 4, 8, 12, 15]
        )

    fig.colorbar(
        magnitude_artist,
        ax=axes[:, 1].tolist(),
        label="Gradient magnitude: intensity units",
        shrink=0.8,
    )

    fig.colorbar(
        pooled_artist,
        ax=axes[:, 3].tolist(),
        label="Mean normalized orientation value",
        shrink=0.8,
    )

    fig.suptitle(
        f"TRAIN HOG examples | {config['name']} (provisional)\n"
        "Shared scales across images; cyan sticks show "
        "gradient directions"
    )

    figure_path = output / "hog_examples.png"

    fig.savefig(
        figure_path,
        dpi=150,
    )
    plt.close(fig)

    source_files = (
        "grayscale.py",
        "hog_cells.py",
        "hog_features.py",
        "hog_dictionary.py",
        "preview_hog.py",
        "data_io.py",
        "audit_dataset.py",
        "preprocessing.py",
        "filters.py",
        "contrast.py",
        "resizing.py",
    )

    metadata = {
        "configuration": config,
        "selection": (
            "Same three frozen TRAIN examples as "
            "colour, LBP and GLCM previews"
        ),
        "colour_metadata_sha256": sha256(colour_path),
        "config_sha256": sha256(config_path),
        "split_manifest_sha256": sha256(manifest_path),
        "dictionaries": {
            subgroup: {
                "path": str(path),
                "sha256": sha256(path),
                "feature_count": (
                    dictionaries[subgroup]["feature_count"]
                ),
            }
            for subgroup, path in dictionary_paths.items()
        },
        "examples": [
            example["identity"]
            for example in examples
        ],
        "display": {
            "gradient_magnitude": (
                "Shared linear scale across all images"
            ),
            "overlay": (
                "Average each cell's normalized votes across "
                "overlapping blocks; shared glyph-length scale"
            ),
            "overlay_maximum": vote_max,
            "pooled_heatmap": (
                "16 regions by 9 bins; average the four "
                "local-cell coordinates for display only; "
                "shared linear scale"
            ),
            "csv": (
                "Full descriptors without display averaging"
            ),
        },
        "source_sha256": {
            name: sha256(project_root / "src" / name)
            for name in source_files
        },
        "output_sha256": {
            path.name: sha256(path)
            for path in (
                figure_path,
                output / "hog_examples.csv",
                output / "pooled_hog_examples.csv",
            )
        },
        "scope": (
            "Three TRAIN examples; no VAL selection, "
            "classifier evaluation or full-split feature cache"
        ),
    }

    metadata_path = (
        output / "hog_examples_metadata.json"
    )
    metadata_path.write_text(
        json.dumps(metadata, indent=2) + "\n",
        encoding="utf-8",
    )

    for example in examples:
        print(
            example["identity"]["image_id"],
            "| HOG:", example["hog"].shape,
            "| pooled:", example["pooled_hog"].shape,
        )

    print("Saved figure:", figure_path)
    print("Saved two descriptor CSVs and metadata to:", output)


if __name__ == "__main__":
    make_preview(
        Path(__file__).resolve().parents[2]
    )

