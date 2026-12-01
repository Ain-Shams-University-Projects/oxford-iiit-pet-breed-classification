import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from numpy.lib.format import open_memmap

from src.common.data_io import load_rgb, load_split
from src.common.metrics import macro_f1_score
from src.method1_handcrafted.handcrafted_features import (
    handcrafted_feature_slices,
    handcrafted_features,
)
from src.common.nearest_neighbors import (
    apply_standardizer,
    fit_standardizer,
    predict_1nn_euclidean,
)
from src.preprocessing.pipeline import load_experiments, preprocess_image


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = PROJECT_ROOT / "configs" / "preprocessing.json"
FEATURE_ROOT = PROJECT_ROOT / "features" / "preprocessing_ablation"
RESULT_ROOT = PROJECT_ROOT / "results" / "preprocessing" / "ablation"

def select_config(name):
    final_configs = {
        "final_stretch_64": {
            "name": "final_stretch_64",
            "size": 64,
            "filter": "none",
            "contrast": "stretch",
            "normalize": False,
        }
    }

    if name in final_configs:
        return final_configs[name]

    experiments = load_experiments(CONFIG_PATH)

    matches = [
        config
        for config in experiments
        if config["name"] == name
    ]

    if len(matches) != 1:
        valid = ", ".join(
            [
                config["name"]
                for config in experiments
            ]
            + list(final_configs)
        )

        raise ValueError(
            f"Unknown configuration {name!r}. "
            f"Valid choices: {valid}"
        )

    return matches[0]

def extract_split(split, config, feature_count, output_directory):
    records = load_split(PROJECT_ROOT, split)
    matrix_path = output_directory / f"{split}_handcrafted.npy"
    labels_path = output_directory / f"{split}_labels.npy"
    ids_path = output_directory / f"{split}_ids.json"

    if matrix_path.exists() or labels_path.exists() or ids_path.exists():
        raise FileExistsError(
            f"Partial or previous {split} output exists in {output_directory}. "
            "Remove that configuration directory before rerunning it."
        )

    matrix = open_memmap(
        matrix_path,
        mode="w+",
        dtype=np.float64,
        shape=(len(records), feature_count),
    )
    labels = np.empty(len(records), dtype=np.int64)
    image_ids = []
    started = perf_counter()

    for index, record in enumerate(records):
        image = load_rgb(record["image_path"])
        processed = preprocess_image(image, config)
        matrix[index] = handcrafted_features(processed)
        labels[index] = record["label"]
        image_ids.append(record["image_id"])

        completed = index + 1
        if completed % 100 == 0 or completed == len(records):
            print(f"{split.upper()}: {completed}/{len(records)}", flush=True)

    matrix.flush()
    np.save(labels_path, labels, allow_pickle=False)
    ids_path.write_text(
        json.dumps(image_ids, indent=2),
        encoding="utf-8",
    )

    return perf_counter() - started


def evaluate(config_name):
    config = select_config(config_name)
    feature_count = handcrafted_feature_slices(config["size"])[
        "pooled_hog"
    ][1]
    feature_directory = FEATURE_ROOT / config_name
    result_directory = RESULT_ROOT / config_name
    metrics_path = result_directory / "metrics.json"

    if metrics_path.exists():
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        print("Experiment is already complete.")
        print("VAL accuracy:", round(metrics["val_accuracy"], 4))
        print("Results:", result_directory)
        return metrics

    feature_directory.mkdir(parents=True, exist_ok=True)
    result_directory.mkdir(parents=True, exist_ok=True)

    print("Configuration:", config_name)
    print("Fixed descriptor: all handcrafted families")
    print("Fixed classifier: standardized Euclidean 1-NN")
    print("Feature count:", feature_count)

    extraction_seconds = {}
    for split in ("train", "val"):
        print()
        print(f"Extracting {split.upper()} features...")
        extraction_seconds[split] = extract_split(
            split,
            config,
            feature_count,
            feature_directory,
        )

    train = np.load(
        feature_directory / "train_handcrafted.npy",
        mmap_mode="r",
        allow_pickle=False,
    )
    val = np.load(
        feature_directory / "val_handcrafted.npy",
        mmap_mode="r",
        allow_pickle=False,
    )
    train_labels = np.load(
        feature_directory / "train_labels.npy",
        allow_pickle=False,
    )
    val_labels = np.load(
        feature_directory / "val_labels.npy",
        allow_pickle=False,
    )

    print()
    print("Fitting standardizer on TRAIN only...")
    mean, std = fit_standardizer(train)
    standardized_train = apply_standardizer(train, mean, std)
    standardized_val = apply_standardizer(val, mean, std)

    print("Running 1-NN on VAL...")
    prediction_started = perf_counter()
    predictions = predict_1nn_euclidean(
        standardized_train,
        train_labels,
        standardized_val,
        query_batch_size=64,
    )
    prediction_seconds = perf_counter() - prediction_started
    accuracy = float(np.mean(predictions == val_labels))
    macro_f1 = macro_f1_score(val_labels, predictions)

    np.save(
        result_directory / "val_predictions.npy",
        predictions,
        allow_pickle=False,
    )
    np.save(result_directory / "train_mean.npy", mean, allow_pickle=False)
    np.save(result_directory / "train_std.npy", std, allow_pickle=False)

    metrics = {
        "status": "complete",
        "configuration": config,
        "descriptor": "all_handcrafted",
        "classifier": "1-NN",
        "distance": "standardized_euclidean",
        "standardizer_fit_split": "train",
        "selection_split": "val",
        "train_shape": list(train.shape),
        "val_shape": list(val.shape),
        "feature_count": feature_count,
        "val_accuracy": accuracy,
        "val_macro_f1": macro_f1,
        "extraction_seconds": extraction_seconds,
        "prediction_seconds": prediction_seconds,
    }
    metrics_path.write_text(
        json.dumps(metrics, indent=2),
        encoding="utf-8",
    )

    print()
    print("VAL accuracy:", round(accuracy, 4))
    print("VAL macro-F1:", round(macro_f1, 4))
    print("Results saved to:", result_directory)
    return metrics


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run one controlled preprocessing ablation on TRAIN/VAL."
    )
    parser.add_argument(
        "--config",
        required=True,
        help="Configuration name from configs/preprocessing.json",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    evaluate(args.config)


if __name__ == "__main__":
    main()


