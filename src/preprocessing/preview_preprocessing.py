import csv
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from src.preprocessing.contrast import contrast_rgb, histogram256
from src.common.data_io import load_sample, load_split
from src.preprocessing.filters import (
    gaussian_filter,
    mean_filter,
    median_filter,
)


def make_preview(project_root):
    project_root = Path(project_root)

    records = load_split(project_root, "train")
    sample = load_sample(records[0])
    original = sample["image"]
    original_copy = original.copy()

    # Every variant starts from the same original image.
    variants = [
        (
            "original",
            "Original",
            original,
        ),
        (
            "mean",
            "Mean: 3 x 3",
            mean_filter(original, 3),
        ),
        (
            "gaussian",
            "Gaussian: 3 x 3, sigma=1",
            gaussian_filter(original, 3, 1.0),
        ),
        (
            "median",
            "Median: 3 x 3",
            median_filter(original, 3),
        ),
        (
            "equalize",
            "Equalization: HSV V",
            contrast_rgb(original, "equalize"),
        ),
        (
            "stretch",
            "Stretching: HSV V",
            contrast_rgb(original, "stretch"),
        ),
    ]

    if not np.array_equal(original, original_copy):
        raise ValueError(
            "A preprocessing operation changed the original image"
        )

    histograms = []

    for name, title, image in variants:
        if (
            image.shape != original.shape
            or not np.all(np.isfinite(image))
        ):
            raise ValueError(
                f"{name}: invalid shape or nonfinite output"
            )

        if image.min() < 0 or image.max() > 255:
            raise ValueError(
                f"{name}: output outside 0-255"
            )

        counts = histogram256(
            np.max(image, axis=2)
        )

        if int(counts.sum()) != (
            original.shape[0] * original.shape[1]
        ):
            raise ValueError(
                f"{name}: histogram does not count every pixel"
            )

        histograms.append(counts)

    output_dir = (
        project_root / "results" / "preprocessing"
    )
    output_dir.mkdir(
        parents=True, exist_ok=True
    )

    figure_path = (
        output_dir / "filters_and_contrast.png"
    )
    csv_path = (
        output_dir / "filters_and_contrast_histograms.csv"
    )
    metadata_path = (
        output_dir / "filters_and_contrast_metadata.json"
    )

    fig, axes = plt.subplots(
        2,
        len(variants),
        figsize=(18, 6),
        layout="constrained",
    )

    ymax = 1.05 * max(
        int(counts.max())
        for counts in histograms
    )

    for column, (
        (name, title, image), counts
    ) in enumerate(zip(variants, histograms)):
        axes[0, column].imshow(
            image.astype(np.float64) / 255.0,
            interpolation="nearest",
        )
        axes[0, column].set_title(
            title, fontsize=10
        )
        axes[0, column].axis("off")

        axes[1, column].plot(
            np.arange(256),
            counts,
            color="steelblue",
            linewidth=1,
        )
        axes[1, column].set_xlim(0, 255)
        axes[1, column].set_ylim(0, ymax)
        axes[1, column].set_xlabel(
            "HSV value level (0-255)"
        )
        axes[1, column].grid(alpha=0.2)

    axes[1, 0].set_ylabel("Pixel count")

    fig.suptitle(
        f"{sample['image_id']} | TRAIN | "
        "Independent changes at original resolution",
        fontsize=13,
    )

    fig.savefig(figure_path, dpi=150)
    plt.close(fig)

    with csv_path.open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.writer(stream)
        writer.writerow(
            ["image_id", "variant", "level", "count"]
        )

        for (
            name, title, image
        ), counts in zip(variants, histograms):
            for level, count in enumerate(counts):
                writer.writerow([
                    sample["image_id"],
                    name,
                    level,
                    int(count),
                ])

    metadata = {
        "image_id": sample["image_id"],
        "label": sample["label"],
        "split": "train",
        "selection": (
            "First record in the frozen TRAIN order"
        ),
        "image_shape": list(original.shape),
        "source_image_sha256": hashlib.sha256(
            sample["image_path"].read_bytes()
        ).hexdigest(),
        "split_manifest_sha256": hashlib.sha256(
            (
                project_root
                / "splits"
                / "split_manifest.json"
            ).read_bytes()
        ).hexdigest(),
        "filter_kernel_size": 3,
        "gaussian_sigma": 1.0,
        "filter_padding": "numpy reflect",
        "contrast_channel": "HSV value",
        "histogram_channel": (
            "HSV value = max(R, G, B)"
        ),
        "histogram_bins": 256,
        "histogram_quantization": (
            "floor(value + 0.5)"
        ),
        "histogram_scale": (
            "Raw pixel counts; common axes across variants"
        ),
        "operation_order": (
            "Each operation applied independently to the original"
        ),
        "resolution": (
            "Original; no preprocessing resize"
        ),
        "display_scale": (
            "RGB divided by 255; no per-panel rescaling"
        ),
        "variants": [
            name
            for name, title, image in variants
        ],
        "figure": figure_path.name,
        "histogram_csv": csv_path.name,
    }

    metadata_path.write_text(
        json.dumps(metadata, indent=2) + "\n",
        encoding="utf-8",
    )

    print("Image ID:", sample["image_id"])
    print("Original shape:", original.shape)
    print(
        "Histogram pixel count:",
        int(histograms[0].sum()),
    )
    print(
        "Original unchanged:",
        np.array_equal(original, original_copy),
    )
    print("Saved:", figure_path)
    print("Saved:", csv_path)
    print("Saved:", metadata_path)


if __name__ == "__main__":
    make_preview(
        Path(__file__).resolve().parents[2]
    )

