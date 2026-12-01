import csv
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from src.common.data_io import load_sample, load_split
from src.method1_handcrafted.glcm_dictionary import glcm_feature_dictionary
from src.method1_handcrafted.glcm_features import (
    GLCM_DIM, GLCM_LEVELS, GLCM_OFFSETS, STAT_NAMES,
    glcm_feature_names, glcm_features, glcm_matrix, quantize_grayscale,
)
from src.preprocessing.pipeline import load_experiments, preprocess_image


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def make_preview(project_root):
    project_root = Path(project_root)

    config_path = project_root / "configs" / "preprocessing.json"
    config = load_experiments(config_path)[0]

    colour_path = (
        project_root / "results" / "colour" / "colour_examples_metadata.json"
    )
    colour = json.loads(colour_path.read_text(encoding="utf-8"))

    if config != colour["configuration"]:
        raise ValueError("Colour and GLCM configurations must match")

    manifest_path = project_root / "splits" / "split_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    train = {
        record["image_id"]: record
        for record in load_split(project_root, "train")
    }

    choices = colour["examples"]

    if len(choices) != 3 or len({x["image_id"] for x in choices}) != 3:
        raise ValueError("Expected three distinct colour-example IDs")

    examples = []

    for choice in choices:
        if choice["image_id"] not in train:
            raise ValueError("Example is not in TRAIN")

        record = train[choice["image_id"]]
        source_hash = sha256(record["image_path"])

        if (
            record["label"] != choice["label"]
            or source_hash != choice["source_sha256"]
        ):
            raise ValueError("Example label or source image has changed")

        image = preprocess_image(load_sample(record)["image"], config)
        quantized = quantize_grayscale(image)
        vector = glcm_features(image)

        if vector.shape != (GLCM_DIM,) or not np.isfinite(vector).all():
            raise ValueError("Invalid GLCM descriptor")

        info = manifest["class_map"][str(record["label"] + 1)]

        examples.append({
            "image_id": record["image_id"],
            "label": record["label"],
            "breed": info["name"],
            "species": "cat" if info["species_id"] == 1 else "dog",
            "source_sha256": source_hash,
            "image": image,
            "matrix": glcm_matrix(quantized, GLCM_OFFSETS[0]),
            "vector": vector,
        })

    dictionary = glcm_feature_dictionary(config)
    names = glcm_feature_names()

    if (
        [c["index"] for c in dictionary["columns"]] != list(range(GLCM_DIM))
        or [c["name"] for c in dictionary["columns"]] != names
        or len(set(names)) != GLCM_DIM
    ):
        raise ValueError("Dictionary indices or names are inconsistent")

    output = project_root / "results" / "glcm"
    feature_dir = project_root / "features"

    output.mkdir(parents=True, exist_ok=True)
    feature_dir.mkdir(parents=True, exist_ok=True)

    dictionary_path = feature_dir / f"glcm_dictionary_{config['name']}.json"
    dictionary_path.write_text(
        json.dumps(dictionary, indent=2) + "\n",
        encoding="utf-8",
    )

    with (output / "glcm_examples.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.writer(stream)
        writer.writerow(["image_id", "label", "breed", "species", *names])

        for example in examples:
            writer.writerow([
                example["image_id"],
                example["label"],
                example["breed"],
                example["species"],
                *example["vector"].tolist(),
            ])

    # Show the same offset for every image using one probability scale.
    fig, axes = plt.subplots(
        3, 2, figsize=(9, 11), layout="constrained"
    )

    vmax = max(float(e["matrix"].max()) for e in examples)

    for row, example in enumerate(examples):
        axes[row, 0].imshow(
            example["image"] / 255,
            interpolation="nearest",
        )
        axes[row, 0].set_title(example["image_id"])
        axes[row, 0].axis("off")

        artist = axes[row, 1].imshow(
            example["matrix"],
            origin="upper",
            cmap="viridis",
            vmin=0,
            vmax=vmax,
            interpolation="nearest",
        )

        axes[row, 1].set_title("Symmetric GLCM: (dr, dc) = (0, 1)")
        axes[row, 1].set_xlabel("Neighbour gray level j")
        axes[row, 1].set_ylabel("Reference gray level i")

        ticks = [0, 4, 8, 12, GLCM_LEVELS - 1]
        axes[row, 1].set_xticks(ticks)
        axes[row, 1].set_yticks(ticks)

    fig.colorbar(
        artist,
        ax=axes[:, 1].tolist(),
        label="Pair probability",
        shrink=0.8,
    )
    fig.suptitle(
        f"TRAIN GLCM examples | {config['name']} (provisional)"
    )
    fig.savefig(output / "glcm_examples.png", dpi=150)
    plt.close(fig)

    # Compare all eight offsets, keeping different metrics on separate axes.
    fig, axes = plt.subplots(
        2, 3, figsize=(14, 8), layout="constrained"
    )

    x = np.arange(len(GLCM_OFFSETS))
    labels = [f"({dr},{dc})" for dr, dc in GLCM_OFFSETS]
    units = [
        "Quantized level squared",
        "Dimensionless",
        "Dimensionless",
        "Dimensionless",
        "Bits",
    ]

    for stat_index, axis in enumerate(axes.flat):
        if stat_index == len(STAT_NAMES):
            axis.axis("off")
            continue

        for example in examples:
            values = example["vector"].reshape(-1, len(STAT_NAMES))
            axis.plot(
                x,
                values[:, stat_index],
                marker="o",
                label=example["breed"],
            )

        axis.set_title(STAT_NAMES[stat_index].capitalize())
        axis.set_xticks(
            x, labels, rotation=45, ha="right", fontsize=8
        )
        axis.set_xlabel("Offset (dr, dc)")
        axis.set_ylabel(units[stat_index])
        axis.grid(alpha=0.25)

        if stat_index in (1, 2):
            axis.set_ylim(0, 1.05)
        elif stat_index == 3:
            axis.set_ylim(-1.05, 1.05)
        elif stat_index == 4:
            axis.set_ylim(0, np.log2(GLCM_LEVELS ** 2))
        else:
            axis.set_ylim(bottom=0)

    handles, legend_labels = axes[0, 0].get_legend_handles_labels()
    axes[1, 2].legend(
        handles, legend_labels, loc="center", frameon=False
    )

    fig.suptitle(
        f"TRAIN GLCM statistics | {config['name']} (provisional)"
    )
    fig.savefig(output / "glcm_statistics.png", dpi=150)
    plt.close(fig)

    metadata = {
        "configuration": config,
        "selection": "Same three TRAIN examples as colour and LBP previews",
        "colour_metadata_sha256": sha256(colour_path),
        "config_sha256": sha256(config_path),
        "split_manifest_sha256": sha256(manifest_path),
        "dictionary": str(dictionary_path),
        "feature_count": GLCM_DIM,
        "offsets_row_col": [list(x) for x in GLCM_OFFSETS],
        "statistic_order": list(STAT_NAMES),
        "examples": [
            {
                k: v for k, v in example.items()
                if k not in {"image", "matrix", "vector"}
            }
            for example in examples
        ],
        "display": (
            "Matrices share one probability scale; only offset (0,1) shown. "
            "Statistics show all eight offsets on separate metric axes."
        ),
        "scope": "Three TRAIN examples; no VAL selection or full-split cache",
        "source_sha256": {
            name: sha256(project_root / "src" / name)
            for name in (
                "grayscale.py",
                "glcm_features.py",
                "glcm_dictionary.py",
                "preview_glcm.py",
                "data_io.py",
                "preprocessing.py",
                "filters.py",
                "contrast.py",
                "resizing.py",
            )
        },
    }

    (output / "glcm_examples_metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n",
        encoding="utf-8",
    )

    for example in examples:
        print(example["image_id"], "features:", example["vector"].shape)

    print("Dictionary columns:", len(dictionary["columns"]))
    print("CSV rows:", len(examples), "CSV columns:", 4 + len(names))
    print("Saved:", dictionary_path)
    print("Saved two figures, CSV, and metadata to:", output)


if __name__ == "__main__":
    make_preview(Path(__file__).resolve().parents[2])

