import csv
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm
import numpy as np

from src.common.data_io import load_sample, load_split
from src.method1_handcrafted.lbp_dictionary import lbp_feature_dictionary
from src.method1_handcrafted.lbp_features import (
    GRID_COLS,
    GRID_ROWS,
    LBP_BINS,
    LBP_DIM,
    lbp_feature_names,
    lbp_features,
    uniform_lbp_map,
)
from src.preprocessing.pipeline import (
    load_experiments,
    preprocess_image,
)


def make_preview(project_root):
    project_root = Path(project_root)
    config_path = (
        project_root / "configs" / "preprocessing.json"
    )
    config = load_experiments(config_path)[0]

    colour_path = (
        project_root / "results" / "colour"
        / "colour_examples_metadata.json"
    )
    colour = json.loads(
        colour_path.read_text(encoding="utf-8")
    )

    if config != colour["configuration"]:
        raise ValueError(
            "The colour examples and LBP preview "
            "must use the same configuration"
        )

    manifest_path = (
        project_root / "splits" / "split_manifest.json"
    )
    manifest = json.loads(
        manifest_path.read_text(encoding="utf-8")
    )

    train = {
        record["image_id"]: record
        for record in load_split(project_root, "train")
    }
    choices = colour["examples"]

    if (
        len(choices) != 3
        or len({
            choice["image_id"] for choice in choices
        }) != 3
    ):
        raise ValueError(
            "Expected three distinct colour-example IDs"
        )

    examples = []

    for choice in choices:
        record = train[choice["image_id"]]
        source_hash = hashlib.sha256(
            record["image_path"].read_bytes()
        ).hexdigest()

        if (
            record["label"] != choice["label"]
            or source_hash != choice["source_sha256"]
        ):
            raise ValueError(
                "Sample label or source image differs "
                "from the colour example"
            )

        image = preprocess_image(
            load_sample(record)["image"], config
        )
        codes = uniform_lbp_map(image)
        vector = lbp_features(image)

        if (
            vector.shape != (LBP_DIM,)
            or not np.isfinite(vector).all()
            or not np.allclose(
                vector.reshape(17, LBP_BINS).sum(axis=1),
                1,
            )
        ):
            raise ValueError(
                "Invalid LBP descriptor"
            )

        info = manifest["class_map"][
            str(record["label"] + 1)
        ]

        examples.append({
            "image_id": record["image_id"],
            "label": record["label"],
            "breed": info["name"],
            "species": (
                "cat" if info["species_id"] == 1
                else "dog"
            ),
            "image": image,
            "codes": codes,
            "vector": vector,
            "source_sha256": source_hash,
        })

    dictionary = lbp_feature_dictionary(config)
    names = lbp_feature_names()

    if (
        [
            column["index"]
            for column in dictionary["columns"]
        ] != list(range(LBP_DIM))
        or [
            column["name"]
            for column in dictionary["columns"]
        ] != names
        or len(set(names)) != LBP_DIM
    ):
        raise ValueError(
            "Dictionary indices or names are inconsistent"
        )

    output = project_root / "results" / "lbp"
    feature_dir = project_root / "features"

    output.mkdir(parents=True, exist_ok=True)
    feature_dir.mkdir(parents=True, exist_ok=True)

    dictionary_path = (
        feature_dir
        / f"lbp_dictionary_{config['name']}.json"
    )
    dictionary_path.write_text(
        json.dumps(dictionary, indent=2) + "\n",
        encoding="utf-8",
    )

    with (output / "lbp_examples.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.writer(stream)
        writer.writerow([
            "image_id", "label", "breed", "species",
            *names,
        ])

        for example in examples:
            writer.writerow([
                example["image_id"],
                example["label"],
                example["breed"],
                example["species"],
                *example["vector"].tolist(),
            ])

    fig, axes = plt.subplots(
        3, 4,
        figsize=(16, 11),
        layout="constrained",
    )

    palette = matplotlib.colormaps["tab10"]
    category_norm = BoundaryNorm(
        np.arange(-0.5, LBP_BINS + 0.5),
        LBP_BINS,
    )
    ymax = 1.05 * max(
        float(example["vector"][:LBP_BINS].max())
        for example in examples
    )

    for row, example in enumerate(examples):
        axes[row, 0].imshow(
            example["image"] / 255.0,
            interpolation="nearest",
        )
        axes[row, 0].set_title(
            f"{example['breed']}\n"
            f"{example['image_id']}",
            fontsize=10,
        )
        axes[row, 0].axis("off")

        map_artist = axes[row, 1].imshow(
            example["codes"],
            cmap=palette,
            norm=category_norm,
            interpolation="nearest",
        )

        row_edges = np.linspace(
            0,
            example["codes"].shape[0],
            GRID_ROWS + 1,
            dtype=int,
        )
        col_edges = np.linspace(
            0,
            example["codes"].shape[1],
            GRID_COLS + 1,
            dtype=int,
        )

        for edge in row_edges[1:-1]:
            axes[row, 1].axhline(
                edge - 0.5,
                color="white",
                linewidth=0.7,
            )

        for edge in col_edges[1:-1]:
            axes[row, 1].axvline(
                edge - 0.5,
                color="white",
                linewidth=0.7,
            )

        axes[row, 1].set_title(
            "Uniform LBP map + grid"
        )
        axes[row, 1].axis("off")

        axes[row, 2].bar(
            np.arange(LBP_BINS),
            example["vector"][:LBP_BINS],
            color=palette(np.arange(LBP_BINS)),
        )
        axes[row, 2].set_title(
            "Global LBP histogram"
        )
        axes[row, 2].set_xticks(
            np.arange(LBP_BINS)
        )
        axes[row, 2].set_ylim(0, ymax)
        axes[row, 2].set_xlabel("riu2 label")
        axes[row, 2].set_ylabel("Pixel fraction")

        spatial_artist = axes[row, 3].imshow(
            example["vector"][LBP_BINS:].reshape(
                16, LBP_BINS
            ),
            aspect="auto",
            cmap="viridis",
            vmin=0,
            vmax=1,
            interpolation="nearest",
        )
        axes[row, 3].set_title(
            "Spatial LBP histograms"
        )
        axes[row, 3].set_xticks(
            np.arange(LBP_BINS)
        )
        axes[row, 3].set_yticks(
            np.arange(16),
            [
                f"r{r}c{c}"
                for r in range(GRID_ROWS)
                for c in range(GRID_COLS)
            ],
            fontsize=7,
        )
        axes[row, 3].set_xlabel("riu2 label")

    fig.colorbar(
        map_artist,
        ax=axes[:, 1].tolist(),
        ticks=np.arange(LBP_BINS),
        shrink=0.8,
        label="Label (9: nonuniform)",
    )
    fig.colorbar(
        spatial_artist,
        ax=axes[:, 3].tolist(),
        shrink=0.8,
        label="Cell pixel fraction",
    )

    fig.suptitle(
        f"TRAIN LBP examples | "
        f"{config['name']} (provisional)"
    )
    fig.savefig(
        output / "lbp_examples.png",
        dpi=150,
    )
    plt.close(fig)

    metadata = {
        "configuration": config,
        "selection": (
            "Same three TRAIN examples as the colour preview"
        ),
        "colour_metadata_sha256": hashlib.sha256(
            colour_path.read_bytes()
        ).hexdigest(),
        "config_sha256": hashlib.sha256(
            config_path.read_bytes()
        ).hexdigest(),
        "split_manifest_sha256": hashlib.sha256(
            manifest_path.read_bytes()
        ).hexdigest(),
        "dictionary": str(dictionary_path),
        "feature_count": LBP_DIM,
        "examples": [
            {
                **{
                    key: value
                    for key, value in example.items()
                    if key not in {
                        "image", "codes", "vector"
                    }
                },
                "map_shape": list(
                    example["codes"].shape
                ),
            }
            for example in examples
        ],
        "display": (
            "Discrete label colours; shared global "
            "histogram axes; spatial fractions on 0-1 scale"
        ),
        "scope": (
            "Three TRAIN examples; full split "
            "feature caching comes later"
        ),
        "source_sha256": {
            name: hashlib.sha256(
                (
                    project_root / "src" / name
                ).read_bytes()
            ).hexdigest()
            for name in (
                "grayscale.py",
                "lbp_features.py",
                "lbp_dictionary.py",
                "preview_lbp.py",
                "preprocessing.py",
                "filters.py",
                "contrast.py",
                "resizing.py",
            )
        },
    }

    (output / "lbp_examples_metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n",
        encoding="utf-8",
    )

    for example in examples:
        print(
            example["image_id"],
            "map:", example["codes"].shape,
            "features:", example["vector"].shape,
        )

    print(
        "Dictionary columns:",
        len(dictionary["columns"]),
    )
    print(
        "CSV rows:", len(examples),
        "CSV columns:", 4 + len(names),
    )
    print("Saved:", dictionary_path)
    print(
        "Saved figure, CSV, and metadata to:",
        output,
    )


if __name__ == "__main__":
    make_preview(
        Path(__file__).resolve().parents[2]
    )

