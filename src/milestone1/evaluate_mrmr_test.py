import json
from pathlib import Path
from time import perf_counter

import numpy as np

from src.common.metrics import macro_f1_score
from src.common.nearest_neighbors import (
    apply_standardizer,
    fit_standardizer,
    predict_knn,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]

FEATURE_DIRECTORY = (
    PROJECT_ROOT / "features" / "all_features"
)

MRMR_DIRECTORY = (
    PROJECT_ROOT
    / "results"
    / "milestone1"
    / "mrmr"
)

RESULT_DIRECTORY = (
    MRMR_DIRECTORY / "test"
)


def main():
    selection = json.loads(
        (
            MRMR_DIRECTORY
            / "selected_by_val.json"
        ).read_text(encoding="utf-8")
    )

    feature_count = selection[
        "selected_feature_count"
    ]

    indices = np.load(
        MRMR_DIRECTORY
        / f"k{feature_count}_selected_indices.npy",
        allow_pickle=False,
    )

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

    if indices.shape != (feature_count,):
        raise ValueError(
            "Unexpected selected-index shape"
        )

    if (
        np.any(indices < 0)
        or np.any(indices >= train.shape[1])
        or len(np.unique(indices))
        != feature_count
    ):
        raise ValueError(
            "Invalid selected feature indices"
        )

    print(
        "Selected features:",
        feature_count,
    )

    print(
        "Classifier:",
        selection["classifier_distance"],
        f"{selection['classifier_k']}-NN",
    )

    train_selected = train[:, indices]
    test_selected = test[:, indices]

    mean, std = fit_standardizer(
        train_selected
    )

    standardized_train = apply_standardizer(
        train_selected,
        mean,
        std,
    )

    standardized_test = apply_standardizer(
        test_selected,
        mean,
        std,
    )

    started = perf_counter()

    predictions = predict_knn(
        standardized_train,
        train_labels,
        standardized_test,
        k=selection["classifier_k"],
        distance=selection[
            "classifier_distance"
        ],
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
        "feature_set": "ALL after mRMR",
        "original_feature_count": (
            train.shape[1]
        ),
        "selected_feature_count": (
            feature_count
        ),
        "selection_fit_split": "TRAIN",
        "selection_chosen_split": "VAL",
        "classifier": "K-NN",
        "k": selection["classifier_k"],
        "distance": selection[
            "classifier_distance"
        ],
        "scaling": (
            "TRAIN population mean/std "
            "after feature selection"
        ),
        "val_accuracy_used_for_selection": (
            selection["val_accuracy"]
        ),
        "test_accuracy": accuracy,
        "test_macro_f1": macro_f1,
        "prediction_seconds": elapsed,
    }

    RESULT_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True,
    )

    np.save(
        RESULT_DIRECTORY
        / "test_predictions.npy",
        predictions,
        allow_pickle=False,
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

    (
        RESULT_DIRECTORY / "metrics.json"
    ).write_text(
        json.dumps(
            result,
            indent=2,
        ),
        encoding="utf-8",
    )

    print()
    print(
        "TEST accuracy:",
        round(accuracy, 4),
    )
    print(
        "TEST macro-F1:",
        round(macro_f1, 4),
    )
    print(
        "Prediction seconds:",
        round(elapsed, 3),
    )


if __name__ == "__main__":
    main()