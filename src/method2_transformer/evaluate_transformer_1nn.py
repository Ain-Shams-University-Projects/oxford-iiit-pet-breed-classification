import json
from pathlib import Path
from time import perf_counter

import numpy as np

from src.common.paths import require_feature_cache

from src.common.nearest_neighbors import (
    apply_standardizer,
    fit_standardizer,
    predict_1nn_euclidean,
)


FEATURE_DIRECTORY = Path("features")
RESULT_DIRECTORY = Path(
    "results/transformer"
)

def macro_f1_score(true_labels, predictions):
    classes = np.unique(true_labels)
    scores = []

    for class_label in classes:
        true_positive = np.sum(
            (true_labels == class_label)
            & (predictions == class_label)
        )

        false_positive = np.sum(
            (true_labels != class_label)
            & (predictions == class_label)
        )

        false_negative = np.sum(
            (true_labels == class_label)
            & (predictions != class_label)
        )

        denominator = (
            2 * true_positive
            + false_positive
            + false_negative
        )

        score = (
            0.0
            if denominator == 0
            else 2 * true_positive / denominator
        )

        scores.append(score)

    return float(np.mean(scores))


def main():
    print("Loading cached features...")

    train_features = np.load(
        require_feature_cache(FEATURE_DIRECTORY / "backbone_train.npy"),
        allow_pickle=False,
    )

    train_labels = np.load(
        require_feature_cache(FEATURE_DIRECTORY
        / "backbone_train_labels.npy"),
        allow_pickle=False,
    )

    val_features = np.load(
        require_feature_cache(FEATURE_DIRECTORY / "backbone_val.npy"),
        allow_pickle=False,
    )

    val_labels = np.load(
        require_feature_cache(FEATURE_DIRECTORY
        / "backbone_val_labels.npy"),
        allow_pickle=False,
    )

    print("TRAIN:", train_features.shape)
    print("VAL:", val_features.shape)

    print("Fitting TRAIN standardizer...")

    mean, std = fit_standardizer(
        train_features
    )

    standardized_train = apply_standardizer(
        train_features,
        mean,
        std,
    )

    standardized_val = apply_standardizer(
        val_features,
        mean,
        std,
    )

    print("Running Euclidean 1-NN...")

    start_time = perf_counter()

    predictions = predict_1nn_euclidean(
        standardized_train,
        train_labels,
        standardized_val,
    )

    elapsed = perf_counter() - start_time

    accuracy = float(
        np.mean(predictions == val_labels)
    )

    macro_f1 = macro_f1_score(
        val_labels,
        predictions,
    )

    print("VAL accuracy:", round(accuracy, 4))
    print("VAL macro-F1:", round(macro_f1, 4))
    print("Prediction time:", round(elapsed, 3))
    print("Predictions:", predictions.shape)

    RESULT_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True,
    )

    np.save(
        RESULT_DIRECTORY / "standardizer_mean.npy",
        mean,
        allow_pickle=False,
    )

    np.save(
        RESULT_DIRECTORY / "standardizer_std.npy",
        std,
        allow_pickle=False,
    )

    np.save(
        RESULT_DIRECTORY / "val_predictions_1nn.npy",
        predictions,
        allow_pickle=False,
    )

    metrics = {
        "feature_set": "transformer_backbone",
        "classifier": "1-NN",
        "distance": "standardized_euclidean",
        "train_count": len(train_labels),
        "val_count": len(val_labels),
        "feature_count": train_features.shape[1],
        "val_accuracy": accuracy,
        "val_macro_f1": macro_f1,
        "prediction_seconds": elapsed,
    }

    (
        RESULT_DIRECTORY
        / "val_metrics_1nn.json"
    ).write_text(
        json.dumps(
            metrics,
            indent=2,
        ),
        encoding="utf-8",
    )

    print(
        "Results saved to:",
        RESULT_DIRECTORY,
    )
if __name__ == "__main__":
    main()
