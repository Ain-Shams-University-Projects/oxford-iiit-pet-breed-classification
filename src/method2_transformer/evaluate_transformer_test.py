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

VAL_RESULT_PATH = Path(
    "results/transformer/knn/selected_by_val.json"
)

RESULT_DIRECTORY = Path(
    "results/transformer/test"
)


def main():
    print("Loading Transformer cache...")

    train = np.load(
        require_feature_cache(FEATURE_DIRECTORY / "backbone_train.npy"),
        allow_pickle=False,
    )

    test = np.load(
        require_feature_cache(FEATURE_DIRECTORY / "backbone_test.npy"),
        allow_pickle=False,
    )

    train_labels = np.load(
        require_feature_cache(FEATURE_DIRECTORY / "backbone_train_labels.npy"),
        allow_pickle=False,
    )

    test_labels = np.load(
        require_feature_cache(FEATURE_DIRECTORY / "backbone_test_labels.npy"),
        allow_pickle=False,
    )

    selected = json.loads(
        VAL_RESULT_PATH.read_text(
            encoding="utf-8"
        )
    )

    print("TRAIN:", train.shape)
    print("TEST:", test.shape)
    print(
        "Using VAL-selected classifier:",
        selected["distance"],
        "k =",
        selected["k"],
    )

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
        np.mean(predictions == test_labels)
    )

    macro_f1 = macro_f1_score(
        test_labels,
        predictions,
    )

    result = {
        "model": "torchvision.swin_t",
        "weights": "Swin_T_Weights.IMAGENET1K_V1",
        "feature_count": train.shape[1],
        "classifier": "K-NN",
        "k": selected["k"],
        "distance": selected["distance"],
        "selection": "frozen from VAL",
        "val_accuracy_used_for_selection": (
            selected["val_accuracy"]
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
        RESULT_DIRECTORY / "test_predictions.npy",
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
    print("TEST accuracy:", round(accuracy, 4))
    print("TEST macro-F1:", round(macro_f1, 4))
    print(
        "Results saved to:",
        RESULT_DIRECTORY,
    )


if __name__ == "__main__":
    main()
