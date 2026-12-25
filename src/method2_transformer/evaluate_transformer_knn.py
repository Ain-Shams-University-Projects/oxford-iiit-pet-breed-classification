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


FEATURE_DIRECTORY = Path("features")

RESULT_DIRECTORY = Path(
    "results/transformer/knn"
)

K_VALUES = (3, 5, 9, 15)
DISTANCES = ("euclidean", "cosine")


def main():
    print("Loading Transformer features...")

    train = np.load(
        require_feature_cache(FEATURE_DIRECTORY / "backbone_train.npy"),
        allow_pickle=False,
    )

    val = np.load(
        require_feature_cache(FEATURE_DIRECTORY / "backbone_val.npy"),
        allow_pickle=False,
    )

    train_labels = np.load(
        require_feature_cache(FEATURE_DIRECTORY / "backbone_train_labels.npy"),
        allow_pickle=False,
    )

    val_labels = np.load(
        require_feature_cache(FEATURE_DIRECTORY / "backbone_val_labels.npy"),
        allow_pickle=False,
    )

    print("TRAIN:", train.shape)
    print("VAL:", val.shape)

    print("Fitting standardizer on TRAIN...")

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
            print(
                "Testing",
                distance,
                "k =",
                k,
            )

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
                "feature_set": "swin_t_embedding",
                "feature_count": train.shape[1],
                "classifier": "K-NN",
                "k": k,
                "distance": distance,
                "scaling": "TRAIN population mean/std",
                "val_accuracy": accuracy,
                "val_macro_f1": macro_f1,
                "prediction_seconds": elapsed,
            }

            results.append(result)

            np.save(
                RESULT_DIRECTORY
                / f"{distance}_k{k}_val_predictions.npy",
                predictions,
                allow_pickle=False,
            )

            print(
                "VAL accuracy:",
                round(accuracy, 4),
                "macro-F1:",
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
    print(
        "Results saved to:",
        RESULT_DIRECTORY,
    )


if __name__ == "__main__":
    main()
