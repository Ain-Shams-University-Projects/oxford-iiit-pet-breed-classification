import json
from pathlib import Path
from time import perf_counter

import numpy as np

from src.common.paths import require_feature_cache

from src.common.metrics import (
    macro_f1_score,
)
from src.common.nearest_neighbors import (
    apply_standardizer,
    fit_standardizer,
    predict_1nn_euclidean,
)


FEATURE_DIRECTORY = Path(
    "features/bovw"
)

RESULT_DIRECTORY = Path(
    "results/bovw/vocabulary_selection"
)

VOCABULARY_SIZES = (100, 200, 500)


def validate_histograms(matrix, expected_size):
    if (
        matrix.ndim != 2
        or matrix.shape[1] != expected_size
        or matrix.dtype != np.float32
        or not np.isfinite(matrix).all()
    ):
        raise ValueError(
            "Invalid BoVW feature matrix"
        )

    sums = matrix.sum(axis=1)

    if not np.all(
        np.isclose(sums, 1.0)
        | np.isclose(sums, 0.0)
    ):
        raise ValueError(
            "BoVW rows are not L1-normalised"
        )


def main():
    train_labels = np.load(
        require_feature_cache(FEATURE_DIRECTORY
        / "train_bovw_labels.npy"),
        allow_pickle=False,
    )

    val_labels = np.load(
        require_feature_cache(FEATURE_DIRECTORY
        / "val_bovw_labels.npy"),
        allow_pickle=False,
    )

    RESULT_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True,
    )

    results = []

    for size in VOCABULARY_SIZES:
        print()
        print(
            "Vocabulary size:",
            size,
        )

        train = np.load(
            require_feature_cache(FEATURE_DIRECTORY
            / f"train_bovw_{size}.npy"),
            mmap_mode="r",
            allow_pickle=False,
        )

        val = np.load(
            require_feature_cache(FEATURE_DIRECTORY
            / f"val_bovw_{size}.npy"),
            mmap_mode="r",
            allow_pickle=False,
        )

        validate_histograms(
            train,
            size,
        )

        validate_histograms(
            val,
            size,
        )

        print("TRAIN:", train.shape)
        print("VAL:", val.shape)
        print("L1 normalisation: passed")
        mean, std = fit_standardizer(
            train
        )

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
        started = perf_counter()

        predictions = predict_1nn_euclidean(
            standardized_train,
            train_labels,
            standardized_val,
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
            "vocabulary_size": size,
            "classifier": "1-NN",
            "distance": "euclidean",
            "histogram_normalisation": "L1",
            "scaling": "TRAIN population mean/std",
            "val_accuracy": accuracy,
            "val_macro_f1": macro_f1,
            "prediction_seconds": elapsed,
        }

        results.append(result)

        np.save(
            RESULT_DIRECTORY
            / f"vocabulary_{size}_val_predictions.npy",
            predictions,
            allow_pickle=False,
        )

        print(
            "VAL accuracy:",
            round(accuracy, 4),
        )
        print(
            "VAL macro-F1:",
            round(macro_f1, 4),
        )
        del standardized_train
        del standardized_val

    best = max(
        results,
        key=lambda result: (
            result["val_accuracy"],
            result["val_macro_f1"],
            -result["vocabulary_size"],
        ),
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
    print(
        "SELECTED vocabulary:",
        best["vocabulary_size"],
    )
    print(
        "VAL accuracy:",
        round(best["val_accuracy"], 4),
    )
    print(
        "Results saved to:",
        RESULT_DIRECTORY,
    )


if __name__ == "__main__":
    main()
