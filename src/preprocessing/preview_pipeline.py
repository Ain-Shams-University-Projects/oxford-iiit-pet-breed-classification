import csv
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from src.preprocessing.contrast import histogram256
from src.common.data_io import load_sample, load_split
from src.preprocessing.pipeline import (
    GAUSSIAN_SIGMA,
    KERNEL_SIZE,
    PIPELINE_ORDER,
    load_experiments,
    preprocess_image,
)


def draw_panel(names, images, histograms, title, path):
    fig, axes = plt.subplots(
        2,
        len(names),
        figsize=(2.8 * len(names), 6),
        layout="constrained",
    )

    ymax = 1.05 * max(
        float(
            (
                histograms[name]
                / histograms[name].sum()
            ).max()
        )
        for name in names
    )

    for column, name in enumerate(names):
        image = images[name]
        probabilities = (
            histograms[name]
            / histograms[name].sum()
        )

        axes[0, column].imshow(
            image / 255.0,
            interpolation="nearest",
        )
        axes[0, column].set_title(
            name.replace("_", " "),
            fontsize=10,
        )
        axes[0, column].axis("off")

        axes[1, column].plot(
            np.arange(256),
            probabilities,
            linewidth=1,
        )
        axes[1, column].set_xlim(0, 255)
        axes[1, column].set_ylim(0, ymax)
        axes[1, column].set_xlabel(
            "HSV value level"
        )
        axes[1, column].grid(alpha=0.2)

    axes[1, 0].set_ylabel("Pixel fraction")
    fig.suptitle(title)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def make_preview(project_root):
    project_root = Path(project_root)
    config_path = (
        project_root / "configs" / "preprocessing.json"
    )
    experiments = load_experiments(config_path)

    sample = load_sample(
        load_split(project_root, "train")[0]
    )
    original = sample["image"]
    before = original.copy()
    images, histograms = {}, {}

    for config in experiments:
        name = config["name"]
        image = preprocess_image(original, config)
        counts = histogram256(
            np.max(image, axis=2)
        )

        if int(counts.sum()) != config["size"] ** 2:
            raise ValueError(
                f"{name}: incorrect histogram pixel count"
            )

        images[name] = image
        histograms[name] = counts

        print(
            name,
            image.shape,
            image.dtype,
            "pixels:",
            int(counts.sum()),
        )

    if not np.array_equal(original, before):
        raise ValueError(
            "The original image changed"
        )

    output = (
        project_root / "results" / "preprocessing"
    )
    output.mkdir(parents=True, exist_ok=True)

    panels = {
        "pipeline_transforms_128.png": [
            "baseline_128",
            "mean_128",
            "gaussian_128",
            "median_128",
            "equalize_128",
            "stretch_128",
            "normalize_128",
        ],
        "pipeline_resolutions.png": [
            "baseline_128",
            "baseline_96",
            "baseline_64",
        ],
    }

    for filename, names in panels.items():
        draw_panel(
            names,
            images,
            histograms,
            f"{sample['image_id']} | TRAIN | "
            "Resize -> filter -> contrast -> normalization",
            output / filename,
        )

    with (output / "pipeline_histograms.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.writer(stream)
        writer.writerow([
            "image_id",
            "experiment",
            "level",
            "count",
            "fraction",
        ])

        for config in experiments:
            name = config["name"]
            counts = histograms[name]

            for level, count in enumerate(counts):
                writer.writerow([
                    sample["image_id"],
                    name,
                    level,
                    int(count),
                    float(count / counts.sum()),
                ])

    metadata = {
        "image_id": sample["image_id"],
        "label": sample["label"],
        "split": "train",
        "selection": "First record in frozen TRAIN order",
        "original_shape": list(original.shape),
        "baseline": experiments[0]["name"],
        "pipeline_order": PIPELINE_ORDER,
        "filter_kernel_size": KERNEL_SIZE,
        "gaussian_sigma": GAUSSIAN_SIGMA,
        "filter_padding": "numpy reflect",
        "contrast_and_normalization_channel": "HSV V",
        "normalization": (
            "clip(127.5 + 42.5 * z, 0, 255); "
            "population std; std<=1e-8 unchanged"
        ),
        "resize": (
            "Direct square; INTER_AREA if both dimensions "
            "do not grow, otherwise INTER_LINEAR"
        ),
        "histogram": (
            "256 bins; floor(V+0.5); "
            "figure uses pixel fractions"
        ),
        "display": (
            "RGB/255; nearest display interpolation"
        ),
        "source_image_sha256": hashlib.sha256(
            sample["image_path"].read_bytes()
        ).hexdigest(),
        "config_sha256": hashlib.sha256(
            config_path.read_bytes()
        ).hexdigest(),
        "split_manifest_sha256": hashlib.sha256(
            (
                project_root
                / "splits"
                / "split_manifest.json"
            ).read_bytes()
        ).hexdigest(),
        "source_sha256": {
            name: hashlib.sha256(
                (
                    project_root / "src" / name
                ).read_bytes()
            ).hexdigest()
            for name in (
                "preprocessing.py",
                "filters.py",
                "contrast.py",
                "resizing.py",
            )
        },
        "experiments": experiments,
        "output_shapes": {
            name: list(image.shape)
            for name, image in images.items()
        },
        "histogram_pixel_counts": {
            name: int(counts.sum())
            for name, counts in histograms.items()
        },
    }

    (output / "pipeline_metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n",
        encoding="utf-8",
    )

    print(
        "Original unchanged:",
        np.array_equal(original, before),
    )
    print(
        "Saved two PNG figures, pipeline_histograms.csv, "
        "and pipeline_metadata.json"
    )
    print("Output directory:", output)


if __name__ == "__main__":
    make_preview(
        Path(__file__).resolve().parents[2]
    )

