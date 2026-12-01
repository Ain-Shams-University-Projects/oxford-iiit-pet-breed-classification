import csv
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from src.method1_handcrafted.colour_dictionary import colour_feature_dictionary
from src.method1_handcrafted.colour_features import (
    COLOUR_DIM,
    HUE_BINS,
    RGB_BINS,
    colour_feature_names,
    colour_features,
)
from src.common.data_io import load_sample, load_split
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

    if config["name"] != "baseline_128":
        raise ValueError(
            "This preview expects baseline_128 "
            "as the first configuration"
        )

    manifest_path = (
        project_root / "splits" / "split_manifest.json"
    )
    manifest = json.loads(
        manifest_path.read_text(encoding="utf-8")
    )
    records = load_split(project_root, "train")

    examples = []

    for label in (0, 12, 36):
        record = next(
            record for record in records
            if record["label"] == label
        )
        sample = load_sample(record)
        image = preprocess_image(
            sample["image"], config
        )
        vector = colour_features(image)
        class_info = manifest["class_map"][
            str(label + 1)
        ]

        examples.append({
            "image_id": sample["image_id"],
            "label": label,
            "breed": class_info["name"],
            "species": (
                "cat" if class_info["species_id"] == 1
                else "dog"
            ),
            "image": image,
            "vector": vector,
            "source_sha256": hashlib.sha256(
                record["image_path"].read_bytes()
            ).hexdigest(),
        })

    dictionary = colour_feature_dictionary(config)
    names = colour_feature_names()

    if (
        [
            column["index"]
            for column in dictionary["columns"]
        ] != list(range(COLOUR_DIM))
        or [
            column["name"]
            for column in dictionary["columns"]
        ] != names
        or len(set(names)) != COLOUR_DIM
    ):
        raise ValueError(
            "Dictionary indices or names are inconsistent"
        )

    result_dir = (
        project_root / "results" / "colour"
    )
    feature_dir = project_root / "features"

    result_dir.mkdir(
        parents=True, exist_ok=True
    )
    feature_dir.mkdir(
        parents=True, exist_ok=True
    )

    dictionary_path = (
        feature_dir
        / "colour_dictionary_baseline_128.json"
    )
    dictionary_path.write_text(
        json.dumps(dictionary, indent=2) + "\n",
        encoding="utf-8",
    )

    csv_path = result_dir / "colour_examples.csv"

    with csv_path.open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.writer(stream)
        writer.writerow([
            "image_id",
            "label",
            "breed",
            "species",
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
        3, 3,
        figsize=(12, 10),
        layout="constrained",
    )

    rgb_ymax = 1.05 * max(
        float(example["vector"][24:72].max())
        for example in examples
    )
    hue_ymax = 1.05 * max(
        float(example["vector"][72:90].max())
        for example in examples
    )

    for row, example in enumerate(examples):
        vector = example["vector"]

        axes[row, 0].imshow(
            example["image"] / 255.0,
            interpolation="nearest",
        )
        axes[row, 0].set_title(
            f"{example['breed']} ({example['species']})\n"
            f"{example['image_id']}",
            fontsize=10,
        )
        axes[row, 0].axis("off")

        for channel, color in enumerate(
            ("red", "green", "blue")
        ):
            start = 24 + channel * RGB_BINS

            axes[row, 1].stairs(
                vector[start:start + RGB_BINS],
                np.linspace(
                    0, 1, RGB_BINS + 1
                ),
                color=color,
                label=color,
            )

        axes[row, 1].set_title(
            "RGB histograms: 16 bins per channel"
        )
        axes[row, 1].set_xlim(0, 1)
        axes[row, 1].set_ylim(0, rgb_ymax)
        axes[row, 1].set_xlabel(
            "Normalized RGB intensity"
        )
        axes[row, 1].set_ylabel(
            "Pixel fraction per bin"
        )
        axes[row, 1].legend(fontsize=8)

        axes[row, 2].stairs(
            vector[72:90],
            np.linspace(0, 360, HUE_BINS + 1),
            color="purple",
        )
        axes[row, 2].set_title(
            "Hue histogram: 18 bins"
        )
        axes[row, 2].set_xlim(0, 360)
        axes[row, 2].set_ylim(0, hue_ymax)
        axes[row, 2].set_xlabel(
            "Hue (degrees)"
        )
        axes[row, 2].set_ylabel(
            "Pixel fraction per bin"
        )

    fig.suptitle(
        "TRAIN colour descriptors | "
        "baseline_128 (provisional)"
    )

    figure_path = (
        result_dir / "colour_examples.png"
    )
    fig.savefig(figure_path, dpi=150)
    plt.close(fig)

    metadata = {
        "configuration": config,
        "selection": (
            "First frozen TRAIN record for each "
            "predeclared label: 0,12,36"
        ),
        "examples": [
            {
                key: value
                for key, value in example.items()
                if key not in {"image", "vector"}
            }
            for example in examples
        ],
        "feature_count": COLOUR_DIM,
        "dictionary": str(dictionary_path),
        "config_sha256": hashlib.sha256(
            config_path.read_bytes()
        ).hexdigest(),
        "split_manifest_sha256": hashlib.sha256(
            manifest_path.read_bytes()
        ).hexdigest(),
        "source_sha256": {
            name: hashlib.sha256(
                (
                    project_root / "src" / name
                ).read_bytes()
            ).hexdigest()
            for name in (
                "colour_features.py",
                "colour_dictionary.py",
                "preview_colour.py",
                "preprocessing.py",
                "filters.py",
                "contrast.py",
                "resizing.py",
            )
        },
        "scope": (
            "Three TRAIN examples; full split "
            "feature caches are a later step"
        ),
    }

    metadata_path = (
        result_dir / "colour_examples_metadata.json"
    )
    metadata_path.write_text(
        json.dumps(metadata, indent=2) + "\n",
        encoding="utf-8",
    )

    for example in examples:
        print(
            example["image_id"],
            example["breed"],
            example["species"],
            example["vector"].shape,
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
    print("Saved:", csv_path)
    print("Saved:", figure_path)
    print("Saved:", metadata_path)


if __name__ == "__main__":
    make_preview(
        Path(__file__).resolve().parents[2]
    )

