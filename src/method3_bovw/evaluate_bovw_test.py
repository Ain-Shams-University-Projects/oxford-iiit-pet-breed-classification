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

SELECTION_PATH = Path(
    "results/bovw/knn/selected_by_val.json"
)

RESULT_DIRECTORY = Path(
    "results/bovw/test"
)


def main():
    selected = json.loads(
        SELECTION_PATH.read_text(
            encoding="utf-8"
        )
    )

    vocabulary_size = selected[
        "vocabulary_size"
    ]

    train = np.load(
        require_feature_cache(FEATURE_DIRECTORY
        / f"train_bovw_{vocabulary_size}.npy"),
        mmap_mode="r",
        allow_pickle=False,
    )

    test = np.load(
        require_feature_cache(FEATURE_DIRECTORY
        / f"test_bovw_{vocabulary_size}.npy"),
        mmap_mode="r",
        allow_pickle=False,
    )

    train_labels = np.load(
        require_feature_cache(FEATURE_DIRECTORY
        / "train_bovw_labels.npy"),
        allow_pickle=False,
    )

    test_labels = np.load(
        require_feature_cache(FEATURE_DIRECTORY
        / "test_bovw_labels.npy"),
        allow_pickle=False,
    )

    train_sums = train.sum(axis=1)
    test_sums = test.sum(axis=1)

    if not np.all(
        np.isclose(train_sums, 1.0)
        | np.isclose(train_sums, 0.0)
    ):
        raise ValueError(
            "TRAIN histograms are not L1-normalised"
        )

    if not np.all(
        np.isclose(test_sums, 1.0)
        | np.isclose(test_sums, 0.0)
    ):
        raise ValueError(
            "TEST histograms are not L1-normalised"
        )

    print("TRAIN:", train.shape)
    print("TEST:", test.shape)
    print(
        "Using:",
        selected["distance"],
        "k =",
        selected["k"],
    )
    print("L1 normalisation: passed")
    print("Fitting standardizer on TRAIN only...")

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

    predictions = predict_knn(
        standardized_train,
        train_labels,
        standardized_test,
        k=selected["k"],
        distance=selected["distance"],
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
        "method": "Bag of Visual Words",
        "local_descriptor": "OpenCV SIFT",
        "image_size": 224,
        "maximum_vocabulary_descriptors_per_train_image": 200,
        "vocabulary_size": vocabulary_size,
        "histogram_normalisation": "L1",
        "classifier": "K-NN",
        "distance": selected["distance"],
        "k": selected["k"],
        "selection": "frozen from VAL",
        "val_accuracy_used_for_selection": (
            selected["val_accuracy"]
        ),
        "test_accuracy": accuracy,
        "test_macro_f1": macro_f1,
        "prediction_seconds": elapsed,
        "scaling": "TRAIN population mean/std",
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
        "Results saved to:",
        RESULT_DIRECTORY,
    )


if __name__ == "__main__":
    main()
