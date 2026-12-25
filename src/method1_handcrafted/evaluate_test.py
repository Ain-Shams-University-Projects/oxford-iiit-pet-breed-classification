"""Evaluate frozen 1-NN and VAL-selected K-NN settings on TEST once."""

import json
from pathlib import Path
from time import perf_counter

import numpy as np

from src.common.paths import require_feature_cache

from src.common.metrics import macro_f1_score
from src.common.nearest_neighbors import (
    apply_standardizer,
    fit_standardizer,
    predict_1nn_euclidean,
    predict_knn,
)


CACHE_DIRECTORY = Path("features/handcrafted_final_64")
VAL_DIRECTORY = Path("results/handcrafted_final_64/knn")
RESULT_DIRECTORY = Path("results/handcrafted_final_64/test")


def score(true_labels, predictions):
    return {
        "test_accuracy": float(np.mean(predictions == true_labels)),
        "test_macro_f1": macro_f1_score(true_labels, predictions),
    }


def main():
    train = np.load(require_feature_cache(CACHE_DIRECTORY / "train_handcrafted.npy"), mmap_mode="r")
    test = np.load(require_feature_cache(CACHE_DIRECTORY / "test_handcrafted.npy"), mmap_mode="r")
    train_labels = np.load(require_feature_cache(CACHE_DIRECTORY / "train_labels.npy"))
    test_labels = np.load(require_feature_cache(CACHE_DIRECTORY / "test_labels.npy"))
    dictionary = json.loads(
        (CACHE_DIRECTORY / "dictionary.json").read_text(encoding="utf-8")
    )
    selected = json.loads(
        (VAL_DIRECTORY / "selected_by_val.json").read_text(encoding="utf-8")
    )

    feature_sets = dict(dictionary["component_column_ranges"])
    feature_sets["all_handcrafted"] = [0, train.shape[1]]
    RESULT_DIRECTORY.mkdir(parents=True, exist_ok=True)
    results = []

    for name, (first, stop) in feature_sets.items():
        print(f"\nFeature set: {name}", flush=True)
        mean, std = fit_standardizer(train[:, first:stop])
        standardized_train = apply_standardizer(train[:, first:stop], mean, std)
        standardized_test = apply_standardizer(test[:, first:stop], mean, std)

        started = perf_counter()
        one_predictions = predict_1nn_euclidean(
            standardized_train,
            train_labels,
            standardized_test,
            query_batch_size=64,
        )
        one_result = {
            "feature_set": name,
            "feature_count": stop - first,
            "classifier": "1-NN",
            "distance": "euclidean",
            "k": 1,
            "selection": "fixed project requirement",
            "prediction_seconds": perf_counter() - started,
            **score(test_labels, one_predictions),
        }
        results.append(one_result)
        np.save(
            RESULT_DIRECTORY / f"{name}_1nn_test_predictions.npy",
            one_predictions,
            allow_pickle=False,
        )
        print(
            f"  1-NN euclidean: accuracy={one_result['test_accuracy']:.4f} "
            f"macro-F1={one_result['test_macro_f1']:.4f}",
            flush=True,
        )

        chosen = selected[name]
        started = perf_counter()
        knn_predictions = predict_knn(
            standardized_train,
            train_labels,
            standardized_test,
            k=chosen["k"],
            distance=chosen["distance"],
            query_batch_size=64,
        )
        knn_result = {
            "feature_set": name,
            "feature_count": stop - first,
            "classifier": "K-NN",
            "distance": chosen["distance"],
            "k": chosen["k"],
            "selection": "frozen from VAL",
            "val_accuracy_used_for_selection": chosen["val_accuracy"],
            "prediction_seconds": perf_counter() - started,
            **score(test_labels, knn_predictions),
        }
        results.append(knn_result)
        np.save(
            RESULT_DIRECTORY
            / f"{name}_{chosen['distance']}_k{chosen['k']}_test_predictions.npy",
            knn_predictions,
            allow_pickle=False,
        )
        print(
            f"  selected {chosen['distance']} k={chosen['k']}: "
            f"accuracy={knn_result['test_accuracy']:.4f} "
            f"macro-F1={knn_result['test_macro_f1']:.4f}",
            flush=True,
        )

        del standardized_train, standardized_test

    (RESULT_DIRECTORY / "metrics.json").write_text(
        json.dumps(results, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"\nSaved TEST results to: {RESULT_DIRECTORY}")


if __name__ == "__main__":
    main()

