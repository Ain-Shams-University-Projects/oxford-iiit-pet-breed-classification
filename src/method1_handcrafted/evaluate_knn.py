"""Tune uniform K-NN on VAL for every handcrafted feature set."""

import json
from pathlib import Path
from time import perf_counter

import numpy as np

from src.common.paths import require_feature_cache

from src.common.metrics import macro_f1_score
from src.common.nearest_neighbors import (
    apply_standardizer,
    fit_standardizer,
    predict_knn,
)

CACHE_DIRECTORY = Path("features/handcrafted_final_64")
RESULT_DIRECTORY = Path("results/handcrafted_final_64/knn")
K_VALUES = (3, 5, 9, 15)
DISTANCES = ("euclidean", "cosine")


def main():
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
    dictionary = json.loads(
        (CACHE_DIRECTORY / "dictionary.json").read_text(encoding="utf-8")
    )

    feature_sets = dict(dictionary["component_column_ranges"])
    feature_sets["all_handcrafted"] = [0, train.shape[1]]
    RESULT_DIRECTORY.mkdir(parents=True, exist_ok=True)

    all_results = []
    selected = {}

    for name, (first, stop) in feature_sets.items():
        print(f"\nFeature set: {name} ({stop - first} columns)", flush=True)

        mean, std = fit_standardizer(train[:, first:stop])
        standardized_train = apply_standardizer(train[:, first:stop], mean, std)
        standardized_val = apply_standardizer(val[:, first:stop], mean, std)

        feature_results = []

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
                accuracy = float(np.mean(predictions == val_labels))
                macro_f1 = macro_f1_score(val_labels, predictions)

                result = {
                    "feature_set": name,
                    "feature_count": stop - first,
                    "k": k,
                    "distance": distance,
                    "scaling": "TRAIN population mean/std",
                    "voting": "uniform",
                    "tie_break": "closest neighbour among tied classes",
                    "val_accuracy": accuracy,
                    "val_macro_f1": macro_f1,
                    "prediction_seconds": elapsed,
                }
                feature_results.append(result)
                all_results.append(result)

                np.save(
                    RESULT_DIRECTORY
                    / f"{name}_{distance}_k{k}_val_predictions.npy",
                    predictions,
                    allow_pickle=False,
                )
                print(
                    f"  {distance:9s} k={k:2d}  "
                    f"accuracy={accuracy:.4f}  macro-F1={macro_f1:.4f}",
                    flush=True,
                )

        # Deterministic selection: accuracy, macro-F1, smaller K, Euclidean.
        best = max(
            feature_results,
            key=lambda row: (
                row["val_accuracy"],
                row["val_macro_f1"],
                -row["k"],
                row["distance"] == "euclidean",
            ),
        )
        selected[name] = best
        print(
            f"  SELECTED: {best['distance']} k={best['k']} "
            f"accuracy={best['val_accuracy']:.4f}",
            flush=True,
        )

        del standardized_train, standardized_val

    (RESULT_DIRECTORY / "val_grid.json").write_text(
        json.dumps(all_results, indent=2) + "\n",
        encoding="utf-8",
    )
    (RESULT_DIRECTORY / "selected_by_val.json").write_text(
        json.dumps(selected, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"\nSaved results to: {RESULT_DIRECTORY}")


if __name__ == "__main__":
    main()

