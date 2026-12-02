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

SELECTION_PATH = (
    PROJECT_ROOT
    / "results"
    / "milestone1"
    / "all"
    / "selected_by_val.json"
)

RESULT_DIRECTORY = (
    PROJECT_ROOT
    / "results"
    / "milestone1"
    / "all"
    / "test"
)


def score(true_labels, predictions):
    return {
        "test_accuracy": float(
            np.mean(
                predictions == true_labels
            )
        ),
        "test_macro_f1": macro_f1_score(
            true_labels,
            predictions,
        ),
    }


def main():
    print("Loading ALL features...")

    train = np.load(
        FEATURE_DIRECTORY / "train_all.npy",
        mmap_mode="r",
        allow_pickle=False,
    )

    test = np.load(
        FEATURE_DIRECTORY / "test_all.npy",
        mmap_mode="r",
        allow_pickle=False,
    )

    train_labels = np.load(
        FEATURE_DIRECTORY / "train_labels.npy",
        allow_pickle=False,
    )

    test_labels = np.load(
        FEATURE_DIRECTORY / "test_labels.npy",
        allow_pickle=False,
    )

    selected = json.loads(
        SELECTION_PATH.read_text(
            encoding="utf-8"
        )
    )

    if (
        train.shape != (2944, 3608)
        or test.shape != (3669, 3608)
    ):
        raise ValueError(
            "Unexpected ALL matrix shapes"
        )

    print("TRAIN:", train.shape)
    print("TEST:", test.shape)

    mean, std = fit_standardizer(train)

    standardized_train = apply_standardizer(
        train,
        mean,
        std,
    )

    standardized_test = apply_standardizer(
        test,
        mean,
        std,
    )

    RESULT_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("Running fixed Euclidean 1-NN...")

    started = perf_counter()

    one_predictions = predict_1nn_euclidean(
        standardized_train,
        train_labels,
        standardized_test,
        query_batch_size=64,
    )

    one_result = {
        "feature_set": "ALL",
        "classifier": "1-NN",
        "distance": "euclidean",
        "k": 1,
        "selection": "fixed project requirement",
        "prediction_seconds": (
            perf_counter() - started
        ),
        **score(
            test_labels,
            one_predictions,
        ),
    }

    np.save(
        RESULT_DIRECTORY
        / "1nn_test_predictions.npy",
        one_predictions,
        allow_pickle=False,
    )

    print(
        "1-NN TEST accuracy:",
        round(
            one_result["test_accuracy"],
            4,
        ),
    )
    print(
        "1-NN TEST macro-F1:",
        round(
            one_result["test_macro_f1"],
            4,
        ),
    )

    print()
    print(
        "Running VAL-selected",
        selected["distance"],
        f"{selected['k']}-NN...",
    )

    started = perf_counter()

    knn_predictions = predict_knn(
        standardized_train,
        train_labels,
        standardized_test,
        k=selected["k"],
        distance=selected["distance"],
        query_batch_size=64,
    )

    knn_result = {
        "feature_set": "ALL",
        "classifier": "K-NN",
        "distance": selected["distance"],
        "k": selected["k"],
        "selection": "frozen from VAL",
        "val_accuracy_used_for_selection": (
            selected["val_accuracy"]
        ),
        "prediction_seconds": (
            perf_counter() - started
        ),
        **score(
            test_labels,
            knn_predictions,
        ),
    }

    np.save(
        RESULT_DIRECTORY
        / (
            f"{selected['distance']}"
            f"_k{selected['k']}"
            "_test_predictions.npy"
        ),
        knn_predictions,
        allow_pickle=False,
    )

    (
        RESULT_DIRECTORY / "metrics.json"
    ).write_text(
        json.dumps(
            [
                one_result,
                knn_result,
            ],
            indent=2,
        ),
        encoding="utf-8",
    )

    print(
        "Selected K-NN TEST accuracy:",
        round(
            knn_result["test_accuracy"],
            4,
        ),
    )
    print(
        "Selected K-NN TEST macro-F1:",
        round(
            knn_result["test_macro_f1"],
            4,
        ),
    )
    print(
        "Results saved to:",
        RESULT_DIRECTORY,
    )


if __name__ == "__main__":
    main()