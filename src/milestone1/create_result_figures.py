import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[2]

RESULT_ROOT = PROJECT_ROOT / "results"
FEATURE_ROOT = PROJECT_ROOT / "features"

OUTPUT_DIRECTORY = (
    RESULT_ROOT
    / "milestone1"
    / "figures"
)

CLASS_COUNT = 37


def read_json(path):
    return json.loads(
        path.read_text(encoding="utf-8")
    )


def class_names():
    ids = read_json(
        FEATURE_ROOT
        / "all_features"
        / "train_ids.json"
    )

    labels = np.load(
        FEATURE_ROOT
        / "all_features"
        / "train_labels.npy",
        allow_pickle=False,
    )

    names = [None] * CLASS_COUNT

    for image_id, label in zip(ids, labels):
        if names[int(label)] is None:
            names[int(label)] = (
                image_id.rsplit("_", 1)[0]
                .replace("_", " ")
            )

    if any(name is None for name in names):
        raise ValueError(
            "Could not recover all breed names"
        )

    return names


def plot_preprocessing():
    csv_path = (
        RESULT_ROOT
        / "preprocessing"
        / "ablation_summary.csv"
    )

    with csv_path.open(
        newline="",
        encoding="utf-8",
    ) as file:
        rows = list(
            csv.DictReader(file)
        )

    rows.sort(
        key=lambda row: float(
            row["val_accuracy"]
        )
    )

    names = [
        row["configuration"]
        for row in rows
    ]

    accuracies = [
        100 * float(row["val_accuracy"])
        for row in rows
    ]

    colours = [
        "#166534"
        if name == "baseline_64"
        else "#64748b"
        for name in names
    ]

    figure, axis = plt.subplots(
        figsize=(9, 6)
    )

    bars = axis.barh(
        names,
        accuracies,
        color=colours,
    )

    axis.bar_label(
        bars,
        fmt="%.2f%%",
        padding=3,
        fontsize=8,
    )

    axis.set_xlabel("VAL accuracy (%)")
    axis.set_title(
        "Preprocessing ablation with fixed "
        "handcrafted features and 1-NN"
    )

    axis.grid(
        axis="x",
        alpha=0.25,
    )

    figure.tight_layout()

    figure.savefig(
        OUTPUT_DIRECTORY
        / "preprocessing_val_accuracy.png",
        dpi=200,
    )

    plt.close(figure)


def load_knn_results():
    paths = {
        "Handcrafted colour": (
            RESULT_ROOT
            / "handcrafted_final_64"
            / "knn"
            / "val_grid.json",
            "colour",
        ),
        "Handcrafted LBP": (
            RESULT_ROOT
            / "handcrafted_final_64"
            / "knn"
            / "val_grid.json",
            "lbp",
        ),
        "Handcrafted GLCM": (
            RESULT_ROOT
            / "handcrafted_final_64"
            / "knn"
            / "val_grid.json",
            "glcm",
        ),
        "Handcrafted HOG": (
            RESULT_ROOT
            / "handcrafted_final_64"
            / "knn"
            / "val_grid.json",
            "hog",
        ),
        "Pooled HOG": (
            RESULT_ROOT
            / "handcrafted_final_64"
            / "knn"
            / "val_grid.json",
            "pooled_hog",
        ),
        "All handcrafted": (
            RESULT_ROOT
            / "handcrafted_final_64"
            / "knn"
            / "val_grid.json",
            "all_handcrafted",
        ),
        "Transformer": (
            RESULT_ROOT
            / "transformer"
            / "knn"
            / "val_grid.json",
            None,
        ),
        "BoVW": (
            RESULT_ROOT
            / "bovw"
            / "knn"
            / "val_grid.json",
            None,
        ),
        "ALL": (
            RESULT_ROOT
            / "milestone1"
            / "all"
            / "val_grid.json",
            "ALL",
        ),
    }

    output = {}

    for display_name, (
        path,
        feature_set,
    ) in paths.items():
        rows = read_json(path)

        filtered = []

        for row in rows:
            if (
                 row.get(
                    "classifier",
                    "K-NN",
                )
                != "K-NN"
            ):
                continue

            if (
                feature_set is not None
                and row.get("feature_set")
                != feature_set
            ):
                continue

            filtered.append(row)

        output[display_name] = filtered

    return output


def plot_knn_grid():
    results = load_knn_results()

    figure, axes = plt.subplots(
        1,
        2,
        figsize=(15, 6),
        sharey=True,
    )

    k_values = [3, 5, 9, 15]

    for axis, distance in zip(
        axes,
        ("euclidean", "cosine"),
    ):
        for name, rows in results.items():
            accuracies = []

            for k in k_values:
                match = next(
                    row
                    for row in rows
                    if (
                        row["k"] == k
                        and row["distance"]
                        == distance
                    )
                )

                accuracies.append(
                    100
                    * match["val_accuracy"]
                )

            axis.plot(
                k_values,
                accuracies,
                marker="o",
                linewidth=1.4,
                label=name,
            )

        axis.set_title(
            distance.capitalize()
        )

        axis.set_xlabel("Number of neighbours K")
        axis.set_xticks(k_values)
        axis.grid(alpha=0.25)

    axes[0].set_ylabel(
        "VAL accuracy (%)"
    )

    axes[1].legend(
        bbox_to_anchor=(1.02, 1),
        loc="upper left",
        fontsize=8,
    )

    figure.suptitle(
        "K-NN grid search for every feature set"
    )

    figure.tight_layout()

    figure.savefig(
        OUTPUT_DIRECTORY
        / "knn_val_accuracy_vs_k.png",
        dpi=200,
        bbox_inches="tight",
    )

    plt.close(figure)


def plot_mrmr():
    rows = read_json(
        RESULT_ROOT
        / "milestone1"
        / "mrmr"
        / "val_metrics.json"
    )

    counts = [
        row["selected_feature_count"]
        for row in rows
    ]

    accuracies = [
        100 * row["val_accuracy"]
        for row in rows
    ]

    macro_f1 = [
        100 * row["val_macro_f1"]
        for row in rows
    ]

    figure, axis = plt.subplots(
        figsize=(8, 5)
    )

    axis.plot(
        counts,
        accuracies,
        marker="o",
        linewidth=2,
        label="Accuracy",
    )

    axis.plot(
        counts,
        macro_f1,
        marker="s",
        linewidth=2,
        label="Macro-F1",
    )

    axis.set_xticks(counts)

    axis.set_xlabel(
        "Number of mRMR-selected features"
    )

    axis.set_ylabel("VAL score (%)")

    axis.set_title(
        "mRMR feature-count selection"
    )

    axis.grid(alpha=0.25)
    axis.legend()

    figure.tight_layout()

    figure.savefig(
        OUTPUT_DIRECTORY
        / "mrmr_val_accuracy_vs_features.png",
        dpi=200,
    )

    plt.close(figure)


def confusion_matrix(
    true_labels,
    predictions,
):
    matrix = np.zeros(
        (CLASS_COUNT, CLASS_COUNT),
        dtype=np.int64,
    )

    np.add.at(
        matrix,
        (
            true_labels.astype(np.int64),
            predictions.astype(np.int64),
        ),
        1,
    )

    return matrix


def plot_confusion(
    true_labels,
    predictions,
    names,
    title,
    filename,
):
    counts = confusion_matrix(
        true_labels,
        predictions,
    )

    row_sums = counts.sum(
        axis=1,
        keepdims=True,
    )

    normalized = np.divide(
        counts,
        row_sums,
        out=np.zeros_like(
            counts,
            dtype=np.float64,
        ),
        where=row_sums != 0,
    )

    figure, axis = plt.subplots(
        figsize=(12, 10)
    )

    image = axis.imshow(
        normalized,
        cmap="Blues",
        vmin=0.0,
        vmax=1.0,
    )

    axis.set_title(title)
    axis.set_xlabel("Predicted breed")
    axis.set_ylabel("True breed")

    axis.set_xticks(
        range(CLASS_COUNT),
        labels=names,
        rotation=90,
        fontsize=5,
    )

    axis.set_yticks(
        range(CLASS_COUNT),
        labels=names,
        fontsize=5,
    )

    figure.colorbar(
        image,
        ax=axis,
        label="Row-normalised fraction",
        fraction=0.046,
        pad=0.04,
    )

    figure.tight_layout()

    figure.savefig(
        OUTPUT_DIRECTORY / filename,
        dpi=220,
    )

    plt.close(figure)


def method1_predictions():
    selection = read_json(
        RESULT_ROOT
        / "handcrafted_final_64"
        / "knn"
        / "selected_by_val.json"
    )

    predictions = {}

    for feature_set, setting in (
        selection.items()
    ):
        path = (
            RESULT_ROOT
            / "handcrafted_final_64"
            / "test"
            / (
                f"{feature_set}_"
                f"{setting['distance']}_"
                f"k{setting['k']}_"
                "test_predictions.npy"
            )
        )

        predictions[
            f"Method 1 - {feature_set}"
        ] = np.load(
            path,
            allow_pickle=False,
        )

    return predictions


def plot_all_confusions():
    labels = np.load(
        FEATURE_ROOT
        / "all_features"
        / "test_labels.npy",
        allow_pickle=False,
    )

    predictions = method1_predictions()

    predictions["Transformer"] = np.load(
        RESULT_ROOT
        / "transformer"
        / "test"
        / "test_predictions.npy",
        allow_pickle=False,
    )

    predictions["BoVW"] = np.load(
        RESULT_ROOT
        / "bovw"
        / "test"
        / "test_predictions.npy",
        allow_pickle=False,
    )

    predictions["ALL"] = np.load(
        RESULT_ROOT
        / "milestone1"
        / "all"
        / "test"
        / "cosine_k15_test_predictions.npy",
        allow_pickle=False,
    )

    predictions["mRMR-100"] = np.load(
        RESULT_ROOT
        / "milestone1"
        / "mrmr"
        / "test"
        / "test_predictions.npy",
        allow_pickle=False,
    )

    names = class_names()

    for title, values in predictions.items():
        if values.shape != labels.shape:
            raise ValueError(
                f"Prediction shape mismatch: {title}"
            )

        safe_name = (
            title.lower()
            .replace(" ", "_")
            .replace("-", "_")
        )

        plot_confusion(
            labels,
            values,
            names,
            f"TEST confusion matrix - {title}",
            f"confusion_{safe_name}.png",
        )


def main():
    OUTPUT_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("Creating preprocessing figure...")
    plot_preprocessing()

    print("Creating K-NN grid figure...")
    plot_knn_grid()

    print("Creating mRMR figure...")
    plot_mrmr()

    print("Creating confusion matrices...")
    plot_all_confusions()

    print()
    print(
        "Figures saved to:",
        OUTPUT_DIRECTORY,
    )


if __name__ == "__main__":
    main()