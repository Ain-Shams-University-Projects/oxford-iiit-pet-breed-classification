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
    predict_knn,
)


FEATURE_DIRECTORY = Path(
    "features/bovw"
)

VOCABULARY_SELECTION_PATH = Path(
    "results/bovw/vocabulary_selection/"
    "selected_by_val.json"
)

RESULT_DIRECTORY = Path(
    "results/bovw/knn"
)

K_VALUES = (3, 5, 9, 15)
DISTANCES = ("euclidean", "cosine")


def main():
    vocabulary_selection = json.loads(
        VOCABULARY_SELECTION_PATH.read_text(
            encoding="utf-8"
        )
    )

    vocabulary_size = vocabulary_selection[
        "vocabulary_size"
    ]

    print(
        "Selected vocabulary size:",
        vocabulary_size,
    )

    train = np.load(
        require_feature_cache(FEATURE_DIRECTORY
        / f"train_bovw_{vocabulary_size}.npy"),
        mmap_mode="r",
        allow_pickle=False,
    )

    val = np.load(
        require_feature_cache(FEATURE_DIRECTORY
        / f"val_bovw_{vocabulary_size}.npy"),
        mmap_mode="r",
        allow_pickle=False,
    )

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
    print("Fitting standardizer on TRAIN only...")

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

    results = []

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
                "vocabulary_size": vocabulary_size,
                "classifier": "K-NN",
                "k": k,
                "distance": distance,
                "histogram_normalisation": "L1",
                "val_accuracy": accuracy,
                "val_macro_f1": macro_f1,
                "prediction_seconds": elapsed,
                "scaling": "TRAIN population mean/std",
            }

            results.append(result)

            np.save(
                RESULT_DIRECTORY
                / f"{distance}_k{k}_val_predictions.npy",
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
        results,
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
