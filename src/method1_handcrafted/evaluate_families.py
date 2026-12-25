import json
from pathlib import Path
from time import perf_counter

import numpy as np

from src.common.paths import require_feature_cache

from src.common.metrics import (
    macro_f1_score,
)
from src.method1_handcrafted.handcrafted_features import (
    handcrafted_feature_slices,
)
from src.common.nearest_neighbors import (
    apply_standardizer,
    fit_standardizer,
    predict_1nn_euclidean,
)


CACHE_DIRECTORY = Path(
    "features/handcrafted_final_64"
)

RESULT_DIRECTORY = Path(
    "results/handcrafted_final_64/one_nn"
)


def main():
    print("Loading final 64x64 features...")

    train = np.load(
        require_feature_cache(CACHE_DIRECTORY / "train_handcrafted.npy"),
        mmap_mode="r",
        allow_pickle=False,
    )

    val = np.load(
        require_feature_cache(CACHE_DIRECTORY / "val_handcrafted.npy"),
        mmap_mode="r",
        allow_pickle=False,
    )

    train_labels = np.load(
        require_feature_cache(CACHE_DIRECTORY / "train_labels.npy"),
        allow_pickle=False,
    )

    val_labels = np.load(
        require_feature_cache(CACHE_DIRECTORY / "val_labels.npy"),
        allow_pickle=False,
    )

    feature_sets = handcrafted_feature_slices(64)

    feature_sets["all_handcrafted"] = [
        0,
        train.shape[1],
    ]

    RESULT_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True,
    )

    results = []

    for name, bounds in feature_sets.items():
        start_column, stop_column = bounds

        train_subset = train[
            :,
            start_column:stop_column,
        ]

        val_subset = val[
            :,
            start_column:stop_column,
        ]

        mean, std = fit_standardizer(
            train_subset
        )

        standardized_train = apply_standardizer(
            train_subset,
            mean,
            std,
        )

        standardized_val = apply_standardizer(
            val_subset,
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
            np.mean(predictions == val_labels)
        )

        macro_f1 = macro_f1_score(
            val_labels,
            predictions,
        )

        result = {
            "feature_set": name,
            "feature_count": stop_column - start_column,
            "val_accuracy": accuracy,
            "val_macro_f1": macro_f1,
            "prediction_seconds": elapsed,
        }

        results.append(result)

        np.save(
            RESULT_DIRECTORY
            / f"{name}_val_predictions.npy",
            predictions,
            allow_pickle=False,
        )

        print()
        print("Feature set:", name)
        print("Feature count:", stop_column - start_column)
        print("VAL accuracy:", round(accuracy, 4))
        print("VAL macro-F1:", round(macro_f1, 4))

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
    print("Results saved to:", RESULT_DIRECTORY)


if __name__ == "__main__":
    main()
