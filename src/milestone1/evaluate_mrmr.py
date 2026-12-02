import importlib.metadata
import json
from pathlib import Path
from time import perf_counter

import mrmr
import numpy as np
import pandas as pd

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

DICTIONARY_PATH = (
    FEATURE_DIRECTORY / "dictionary.json"
)

RESULT_DIRECTORY = (
    PROJECT_ROOT
    / "results"
    / "milestone1"
    / "mrmr"
)

MRMR_COUNTS = (20, 50, 100)

CLASSIFIER_K = 15
CLASSIFIER_DISTANCE = "cosine"

EXPECTED_FEATURE_COUNT = 3608


def feature_column_names():
    return [
        f"f{index:04d}"
        for index in range(
            EXPECTED_FEATURE_COUNT
        )
    ]


def selected_indices(selected_names):
    return [
        int(name[1:])
        for name in selected_names
    ]


def method_distribution(
    indices,
    dictionary_columns,
):
    counts = {}

    for index in indices:
        method = dictionary_columns[index][
            "source_feature_set"
        ]

        counts[method] = (
            counts.get(method, 0) + 1
        )

    return counts


def main():
    print("Loading ALL TRAIN and VAL...")

    train = np.load(
        FEATURE_DIRECTORY / "train_all.npy",
        mmap_mode="r",
        allow_pickle=False,
    )

    val = np.load(
        FEATURE_DIRECTORY / "val_all.npy",
        mmap_mode="r",
        allow_pickle=False,
    )

    train_labels = np.load(
        FEATURE_DIRECTORY / "train_labels.npy",
        allow_pickle=False,
    )

    val_labels = np.load(
        FEATURE_DIRECTORY / "val_labels.npy",
        allow_pickle=False,
    )

    dictionary = json.loads(
        DICTIONARY_PATH.read_text(
            encoding="utf-8"
        )
    )

    if (
        train.shape != (2944, EXPECTED_FEATURE_COUNT)
        or val.shape != (736, EXPECTED_FEATURE_COUNT)
        or dictionary["feature_count"] != EXPECTED_FEATURE_COUNT
        or len(dictionary["columns"]) != EXPECTED_FEATURE_COUNT
    ):
        raise ValueError(
            "Unexpected ALL artefacts"
        )

    columns = feature_column_names()

    print(
        "Creating TRAIN DataFrame:",
        train.shape,
    )

    train_frame = pd.DataFrame(
        np.asarray(train),
        columns=columns,
    )

    label_series = pd.Series(
        train_labels,
        name="breed_label",
    )

    RESULT_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True,
    )

    results = []
    selections = {}
    previous_selection = None

    for feature_count in MRMR_COUNTS:
        print()
        print(
            "Running mRMR with k =",
            feature_count,
            flush=True,
        )

        selection_started = perf_counter()

        selected_names = mrmr.mrmr_classif(
            X=train_frame,
            y=label_series,
            K=feature_count,
            relevance="f",
            redundancy="c",
            denominator="mean",
            only_same_domain=False,
            return_scores=False,
            n_jobs=1,
            show_progress=True,
        )

        selection_seconds = (
            perf_counter()
            - selection_started
        )

        indices = selected_indices(
            selected_names
        )

        if len(indices) != feature_count:
            raise ValueError(
                "mRMR returned an unexpected count"
            )

        if (
            previous_selection is not None
            and indices[
                :len(previous_selection)
            ] != previous_selection
        ):
            raise ValueError(
                "Independent mRMR runs produced "
                "inconsistent greedy prefixes"
            )

        previous_selection = indices

        mean, std = fit_standardizer(
            train[:, indices]
        )

        standardized_train = apply_standardizer(
            train[:, indices],
            mean,
            std,
        )

        standardized_val = apply_standardizer(
            val[:, indices],
            mean,
            std,
        )

        prediction_started = perf_counter()

        predictions = predict_knn(
            standardized_train,
            train_labels,
            standardized_val,
            k=CLASSIFIER_K,
            distance=CLASSIFIER_DISTANCE,
            query_batch_size=64,
        )

        prediction_seconds = (
            perf_counter()
            - prediction_started
        )

        accuracy = float(
            np.mean(
                predictions == val_labels
            )
        )

        macro_f1 = macro_f1_score(
            val_labels,
            predictions,
        )

        selected_features = []

        for rank, index in enumerate(
            indices,
            start=1,
        ):
            source = dictionary[
                "columns"
            ][index]

            selected_features.append({
                "rank": rank,
                "all_index": index,
                "name": source["name"],
                "method": source[
                    "source_feature_set"
                ],
                "source_index": source[
                    "source_index"
                ],
            })

        distribution = method_distribution(
            indices,
            dictionary["columns"],
        )

        result = {
            "selected_feature_count": (
                feature_count
            ),
            "mrmr_package": "mrmr-selection",
            "mrmr_version": (
                importlib.metadata.version(
                    "mrmr-selection"
                )
            ),
            "fit_split": "TRAIN",
            "relevance": (
                "ANOVA F-statistic"
            ),
            "redundancy": (
                "absolute Pearson correlation"
            ),
            "combination": (
                "relevance divided by mean "
                "redundancy"
            ),
            "selection_seconds": (
                selection_seconds
            ),
            "classifier": "K-NN",
            "classifier_k": CLASSIFIER_K,
            "classifier_distance": (
                CLASSIFIER_DISTANCE
            ),
            "classifier_selection": (
                "frozen from ALL VAL grid"
            ),
            "scaling": (
                "TRAIN population mean/std "
                "after column selection"
            ),
            "val_accuracy": accuracy,
            "val_macro_f1": macro_f1,
            "prediction_seconds": (
                prediction_seconds
            ),
            "method_distribution": (
                distribution
            ),
        }

        results.append(result)

        selections[
            str(feature_count)
        ] = selected_features

        np.save(
            RESULT_DIRECTORY
            / (
                f"k{feature_count}"
                "_selected_indices.npy"
            ),
            np.asarray(
                indices,
                dtype=np.int64,
            ),
            allow_pickle=False,
        )

        np.save(
            RESULT_DIRECTORY
            / (
                f"k{feature_count}"
                "_val_predictions.npy"
            ),
            predictions,
            allow_pickle=False,
        )

        print(
            "Selection seconds:",
            round(selection_seconds, 2),
        )
        print(
            "Method distribution:",
            distribution,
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
            -result[
                "selected_feature_count"
            ],
        ),
    )

    (
        RESULT_DIRECTORY / "val_metrics.json"
    ).write_text(
        json.dumps(
            results,
            indent=2,
        ),
        encoding="utf-8",
    )

    (
        RESULT_DIRECTORY
        / "selected_features.json"
    ).write_text(
        json.dumps(
            selections,
            indent=2,
        ),
        encoding="utf-8",
    )

    (
        RESULT_DIRECTORY
        / "selected_by_val.json"
    ).write_text(
        json.dumps(
            best,
            indent=2,
        ),
        encoding="utf-8",
    )

    print()
    print("SELECTED BY VAL:")
    print(
        "Feature count:",
        best["selected_feature_count"],
    )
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
