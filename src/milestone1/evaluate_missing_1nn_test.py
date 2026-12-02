import json
from pathlib import Path
from time import perf_counter

import numpy as np

from src.common.metrics import macro_f1_score
from src.common.nearest_neighbors import (
    apply_standardizer,
    fit_standardizer,
    predict_1nn_euclidean,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]

FEATURE_ROOT = PROJECT_ROOT / "features"

RESULT_DIRECTORY = (
    PROJECT_ROOT
    / "results"
    / "milestone1"
    / "one_nn_test"
)


def evaluate(
    name,
    train,
    test,
    train_labels,
    test_labels,
):
    print()
    print("Feature set:", name)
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

    started = perf_counter()

    predictions = predict_1nn_euclidean(
        standardized_train,
        train_labels,
        standardized_test,
        query_batch_size=64,
    )

    elapsed = perf_counter() - started

    accuracy = float(
        np.mean(
            predictions == test_labels
        )
    )

    macro_f1 = macro_f1_score(
        test_labels,
        predictions,
    )

    result = {
        "feature_set": name,
        "feature_count": train.shape[1],
        "classifier": "1-NN",
        "k": 1,
        "distance": "euclidean",
        "scaling": (
            "TRAIN population mean/std"
        ),
        "test_accuracy": accuracy,
        "test_macro_f1": macro_f1,
        "prediction_seconds": elapsed,
    }

    np.save(
        RESULT_DIRECTORY
        / f"{name}_test_predictions.npy",
        predictions,
        allow_pickle=False,
    )

    print(
        "TEST accuracy:",
        round(accuracy, 4),
    )
    print(
        "TEST macro-F1:",
        round(macro_f1, 4),
    )

    return result


def main():
    RESULT_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True,
    )

    results = []

    transformer_train = np.load(
        FEATURE_ROOT / "backbone_train.npy",
        mmap_mode="r",
        allow_pickle=False,
    )

    transformer_test = np.load(
        FEATURE_ROOT / "backbone_test.npy",
        mmap_mode="r",
        allow_pickle=False,
    )

    transformer_train_labels = np.load(
        FEATURE_ROOT
        / "backbone_train_labels.npy",
        allow_pickle=False,
    )

    transformer_test_labels = np.load(
        FEATURE_ROOT
        / "backbone_test_labels.npy",
        allow_pickle=False,
    )

    results.append(
        evaluate(
            "transformer",
            transformer_train,
            transformer_test,
            transformer_train_labels,
            transformer_test_labels,
        )
    )

    bovw_root = FEATURE_ROOT / "bovw"

    bovw_train = np.load(
        bovw_root / "train_bovw_200.npy",
        mmap_mode="r",
        allow_pickle=False,
    )

    bovw_test = np.load(
        bovw_root / "test_bovw_200.npy",
        mmap_mode="r",
        allow_pickle=False,
    )

    bovw_train_labels = np.load(
        bovw_root / "train_bovw_labels.npy",
        allow_pickle=False,
    )

    bovw_test_labels = np.load(
        bovw_root / "test_bovw_labels.npy",
        allow_pickle=False,
    )

    results.append(
        evaluate(
            "bovw",
            bovw_train,
            bovw_test,
            bovw_train_labels,
            bovw_test_labels,
        )
    )

    (
        RESULT_DIRECTORY / "metrics.json"
    ).write_text(
        json.dumps(
            results,
            indent=2,
        ),
        encoding="utf-8",
    )

    print()
    print(
        "Results saved to:",
        RESULT_DIRECTORY,
    )


if __name__ == "__main__":
    main()