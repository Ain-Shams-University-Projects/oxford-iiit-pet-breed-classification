import json
from pathlib import Path
from time import perf_counter

import numpy as np

from src.common.metrics import macro_f1_score
from src.common.nearest_neighbors import (
    apply_standardizer,
    fit_standardizer,
    predict_1nn_euclidean,
    predict_knn,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]

FEATURE_DIRECTORY = (
    PROJECT_ROOT / "features" / "all_features"
)

RESULT_DIRECTORY = (
    PROJECT_ROOT / "results" / "milestone1" / "all"
)

K_VALUES = (3, 5, 9, 15)
DISTANCES = ("euclidean", "cosine")
EXPECTED_FEATURE_COUNT = 3608


def validate_matrix(
    matrix,
    labels,
    expected_rows,
):
    if matrix.shape != (
        expected_rows,
        EXPECTED_FEATURE_COUNT,
    ):
        raise ValueError(
            f"Unexpected matrix shape: {matrix.shape}"
        )

    if labels.shape != (expected_rows,):
        raise ValueError(
            f"Unexpected label shape: {labels.shape}"
        )

    if not np.isfinite(matrix).all():
        raise ValueError(
            "Feature matrix contains invalid values"
        )


def main():
    print("Loading ALL features...")

    train = np.load(
        FEATURE_DIRECTORY / "train_all.npy",
        mmap_mode="r",
        allow_pickle=False,
    )

    val = np.load(
        FEATURE_DIRECTORY / "val_all.npy",
        mmap_mode="r",
        allow_pickle=False,
    )

    train_labels = np.load(
        FEATURE_DIRECTORY / "train_labels.npy",
        allow_pickle=False,
    )

    val_labels = np.load(
        FEATURE_DIRECTORY / "val_labels.npy",
        allow_pickle=False,
    )

    validate_matrix(
        train,
        train_labels,
        2944,
    )

    validate_matrix(
        val,
        val_labels,
        736,
    )

    print("TRAIN:", train.shape)
    print("VAL:", val.shape)
    print("Validation: passed")

    print(
        "Fitting standardizer on TRAIN only..."
    )

    mean, std = fit_standardizer(train)

    standardized_train = apply_standardizer(
        train,
        mean,
        std,
    )

    standardized_val = apply_standardizer(
        val,
        mean,
        std,
    )

    RESULT_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True,
    )

    np.save(
        RESULT_DIRECTORY
        / "standardizer_mean.npy",
        mean,
        allow_pickle=False,
    )

    np.save(
        RESULT_DIRECTORY
        / "standardizer_std.npy",
        std,
        allow_pickle=False,
    )

    results = []

    print()
    print("Running Euclidean 1-NN...")

    started = perf_counter()

    one_predictions = predict_1nn_euclidean(
        standardized_train,
        train_labels,
        standardized_val,
        query_batch_size=64,
    )

    one_elapsed = perf_counter() - started

    one_accuracy = float(
        np.mean(
            one_predictions == val_labels
        )
    )

    one_macro_f1 = macro_f1_score(
        val_labels,
        one_predictions,
    )

    one_result = {
        "feature_set": "ALL",
        "feature_count": EXPECTED_FEATURE_COUNT,
        "classifier": "1-NN",
        "k": 1,
        "distance": "euclidean",
        "scaling": "TRAIN population mean/std",
        "val_accuracy": one_accuracy,
        "val_macro_f1": one_macro_f1,
        "prediction_seconds": one_elapsed,
    }

    results.append(one_result)

    np.save(
        RESULT_DIRECTORY
        / "1nn_val_predictions.npy",
        one_predictions,
        allow_pickle=False,
    )

    print(
        "1-NN accuracy:",
        round(one_accuracy, 4),
    )
    print(
        "1-NN macro-F1:",
        round(one_macro_f1, 4),
    )

    knn_results = []

    for distance in DISTANCES:
        for k in K_VALUES:
            started = perf_counter()

            predictions = predict_knn(
                standardized_train,
                train_labels,
                standardized_val,
                k=k,
                distance=distance,
                query_batch_size=64,
            )

            elapsed = perf_counter() - started

            accuracy = float(
                np.mean(
                    predictions == val_labels
                )
            )

            macro_f1 = macro_f1_score(
                val_labels,
                predictions,
            )

            result = {
                "feature_set": "ALL",
                "feature_count": EXPECTED_FEATURE_COUNT,
                "classifier": "K-NN",
                "k": k,
                "distance": distance,
                "scaling": (
                    "TRAIN population mean/std"
                ),
                "val_accuracy": accuracy,
                "val_macro_f1": macro_f1,
                "prediction_seconds": elapsed,
            }

            results.append(result)
            knn_results.append(result)

            np.save(
                RESULT_DIRECTORY
                / (
                    f"{distance}_k{k}"
                    "_val_predictions.npy"
                ),
                predictions,
                allow_pickle=False,
            )

            print(
                distance,
                "k=",
                k,
                "accuracy=",
                round(accuracy, 4),
                "macro-F1=",
                round(macro_f1, 4),
            )

    best = max(
        knn_results,
        key=lambda result: (
            result["val_accuracy"],
            result["val_macro_f1"],
            -result["k"],
            result["distance"] == "euclidean",
        ),
    )

    (
        RESULT_DIRECTORY / "val_grid.json"
    ).write_text(
        json.dumps(
            results,
            indent=2,
        ),
        encoding="utf-8",
    )

    (
        RESULT_DIRECTORY / "selected_by_val.json"
    ).write_text(
        json.dumps(
            best,
            indent=2,
        ),
        encoding="utf-8",
    )

    print()
    print("SELECTED:")
    print("Distance:", best["distance"])
    print("K:", best["k"])
    print(
        "VAL accuracy:",
        round(best["val_accuracy"], 4),
    )
    print(
        "VAL macro-F1:",
        round(best["val_macro_f1"], 4),
    )


if __name__ == "__main__":
    main()