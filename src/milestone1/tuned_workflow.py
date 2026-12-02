"""Versioned Milestone 1 workflow for the adopted tuned handcrafted setup.

The original baseline artefacts are read-only inputs and are never overwritten.
Run commands from the project root, for example:
    python -m src.milestone1.tuned_workflow handcrafted-test
    python -m src.milestone1.tuned_workflow build-all
    python -m src.milestone1.tuned_workflow mrmr
    python -m src.milestone1.tuned_workflow mrmr-test
    python -m src.milestone1.tuned_workflow full-summary
    python -m src.milestone1.tuned_workflow single-image --image-id Abyssinian_201
"""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from src.common.data_io import load_rgb, load_split
from src.common.metrics import macro_f1_score
from src.common.nearest_neighbors import apply_standardizer, fit_standardizer, predict_knn
from src.method1_handcrafted.handcrafted_features import handcrafted_feature_slices, handcrafted_features
from src.method2_transformer.transformer_features import build_frozen_swin_t, transformer_features
from src.method3_bovw.bovw_features import bovw_histogram
from src.method3_bovw.sift_features import extract_sift_descriptors
from src.preprocessing.pipeline import preprocess_image


ROOT = Path(__file__).resolve().parents[2]
FEATURES = ROOT / "features"
RESULTS = ROOT / "results"
HANDCRAFTED = FEATURES / "handcrafted_tuned_96"
ALL = FEATURES / "all_features_tuned_96"
MRMR = RESULTS / "milestone1_tuned_96" / "mrmr"
HANDCRAFTED_RESULTS = RESULTS / "handcrafted_tuned_96"
CONFIG = {
    "name": "handcrafted_tuned_96",
    "size": 96,
    "filter": "none",
    "contrast": "none",
    "normalize": False,
}
FAMILIES = ("colour", "lbp", "glcm", "hog", "pooled_hog")
FAMILY_WEIGHTS = (2.0, 2.0, 2.0, 1.0, 1.0)
HANDCRAFTED_K = 3
HANDCRAFTED_DISTANCE = "euclidean"


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def family_weight_vector():
    vector = np.ones(5232, dtype=np.float64)
    for family, factor in zip(FAMILIES, FAMILY_WEIGHTS):
        start, stop = handcrafted_feature_slices(96)[family]
        vector[start:stop] = factor / np.sqrt(stop - start)
    return vector


def evaluate_handcrafted_test():
    HANDCRAFTED_RESULTS.mkdir(parents=True, exist_ok=True)
    train = np.load(HANDCRAFTED / "train_handcrafted.npy", mmap_mode="r")
    val = np.load(HANDCRAFTED / "val_handcrafted.npy", mmap_mode="r")
    test = np.load(HANDCRAFTED / "test_handcrafted.npy", mmap_mode="r")
    train_y = np.load(HANDCRAFTED / "train_labels.npy")
    val_y = np.load(HANDCRAFTED / "val_labels.npy")
    test_y = np.load(HANDCRAFTED / "test_labels.npy")
    mean, std = fit_standardizer(train)
    weights = family_weight_vector()
    train_x = apply_standardizer(train, mean, std) * weights
    val_x = apply_standardizer(val, mean, std) * weights
    test_x = apply_standardizer(test, mean, std) * weights
    outputs = {}
    for split, matrix, labels in (("val", val_x, val_y), ("test", test_x, test_y)):
        started = perf_counter()
        predictions = predict_knn(train_x, train_y, matrix, HANDCRAFTED_K, HANDCRAFTED_DISTANCE)
        outputs[split] = {
            "accuracy": float(np.mean(predictions == labels)),
            "macro_f1": macro_f1_score(labels, predictions),
            "prediction_seconds": perf_counter() - started,
        }
        np.save(HANDCRAFTED_RESULTS / f"{split}_predictions.npy", predictions, allow_pickle=False)
    np.save(HANDCRAFTED_RESULTS / "standardizer_mean.npy", mean, allow_pickle=False)
    np.save(HANDCRAFTED_RESULTS / "standardizer_std.npy", std, allow_pickle=False)
    metadata = {
        "configuration": CONFIG,
        "feature_count": 5232,
        "family_order": list(FAMILIES),
        "family_weights": list(FAMILY_WEIGHTS),
        "weighting_rule": "factor / sqrt(number of family columns), applied after TRAIN standardisation",
        "classifier": {"name": "K-NN", "k": HANDCRAFTED_K, "distance": HANDCRAFTED_DISTANCE},
        "selection_policy": "configuration, weights, k, and distance selected on VAL only",
        "results": outputs,
    }
    write_json(HANDCRAFTED_RESULTS / "metrics.json", metadata)
    print(json.dumps(metadata, indent=2))


def build_all():
    from src.milestone1 import build_all_dictionary as dictionary_builder
    from src.milestone1 import build_all_features as feature_builder

    if ALL.exists() and any(ALL.iterdir()):
        raise FileExistsError(f"Versioned output already exists: {ALL}")
    ALL.mkdir(parents=True, exist_ok=True)

    def tuned_source_paths(split):
        return {
            "handcrafted_matrix": HANDCRAFTED / f"{split}_handcrafted.npy",
            "handcrafted_labels": HANDCRAFTED / f"{split}_labels.npy",
            "handcrafted_ids": HANDCRAFTED / f"{split}_ids.json",
            "transformer_matrix": FEATURES / f"backbone_{split}.npy",
            "transformer_labels": FEATURES / f"backbone_{split}_labels.npy",
            "transformer_ids": FEATURES / f"backbone_{split}_ids.json",
            "bovw_matrix": FEATURES / "bovw" / f"{split}_bovw_200.npy",
            "bovw_labels": FEATURES / "bovw" / f"{split}_bovw_labels.npy",
            "bovw_ids": FEATURES / "bovw" / f"{split}_bovw_ids.json",
        }

    feature_builder.OUTPUT_DIRECTORY = ALL
    feature_builder.source_paths = tuned_source_paths
    feature_builder.main()

    dictionary_builder.HANDCRAFTED_PATH = HANDCRAFTED / "dictionary.json"
    dictionary_builder.ALL_DICTIONARY_PATH = ALL / "dictionary.json"
    dictionary_builder.main()
    dictionary = read_json(ALL / "dictionary.json")
    dictionary["adopted_handcrafted_policy"] = {
        "configuration": CONFIG,
        "family_order": list(FAMILIES),
        "family_weights": list(FAMILY_WEIGHTS),
        "note": "Weights belong to the tuned Handcrafted classifier; raw ALL columns remain unweighted.",
    }
    dictionary["baseline_preserved_at"] = "features/all_features"
    write_json(ALL / "dictionary.json", dictionary)


def configure_mrmr_modules():
    from src.milestone1 import evaluate_mrmr as selection
    from src.milestone1 import evaluate_mrmr_test as test
    selection.FEATURE_DIRECTORY = ALL
    selection.DICTIONARY_PATH = ALL / "dictionary.json"
    selection.RESULT_DIRECTORY = MRMR
    selection.EXPECTED_FEATURE_COUNT = 6200
    test.FEATURE_DIRECTORY = ALL
    test.MRMR_DIRECTORY = MRMR
    test.RESULT_DIRECTORY = MRMR / "test"
    return selection, test


def run_mrmr():
    selection, _ = configure_mrmr_modules()
    selection.main()


def run_mrmr_test():
    _, test = configure_mrmr_modules()
    test.main()


def full_summary():
    tuned_handcrafted = read_json(HANDCRAFTED_RESULTS / "metrics.json")
    baseline_handcrafted = read_json(RESULTS / "handcrafted_final_64" / "test" / "metrics.json")
    tuned_mrmr_val = read_json(MRMR / "selected_by_val.json")
    tuned_mrmr_test = read_json(MRMR / "test" / "metrics.json")
    baseline_mrmr_val = read_json(RESULTS / "milestone1" / "mrmr" / "selected_by_val.json")
    baseline_mrmr_test = read_json(RESULTS / "milestone1" / "mrmr" / "test" / "metrics.json")
    summary = {
        "status": "complete",
        "baseline_preserved": True,
        "handcrafted": {
            "baseline": baseline_handcrafted,
            "tuned_96": tuned_handcrafted,
        },
        "all_after_mrmr": {
            "baseline": {"val": baseline_mrmr_val, "test": baseline_mrmr_test},
            "tuned_96": {"val": tuned_mrmr_val, "test": tuned_mrmr_test},
        },
    }
    write_json(RESULTS / "milestone1_tuned_96" / "full_dataset_evaluation.json", summary)
    print(json.dumps(summary, indent=2))


def single_image(image_id):
    records = load_split(ROOT, "test")
    matches = [row for row in records if row["image_id"] == image_id]
    if len(matches) != 1:
        raise ValueError(f"Expected one TEST image_id, found {len(matches)}: {image_id}")
    row = matches[0]
    image = load_rgb(row["image_path"])
    handcrafted = handcrafted_features(preprocess_image(image, CONFIG))
    model = build_frozen_swin_t()
    transformer = transformer_features(image, model)
    descriptors = extract_sift_descriptors(image, max_descriptors=200)
    vocabulary = np.load(FEATURES / "bovw" / "vocabulary_200.npy")
    bovw = bovw_histogram(descriptors, vocabulary)
    vector = np.concatenate((handcrafted, transformer, bovw)).reshape(1, -1)
    selection = read_json(MRMR / "selected_by_val.json")
    count = selection["selected_feature_count"]
    indices = np.load(MRMR / f"k{count}_selected_indices.npy")
    train = np.load(ALL / "train_all.npy", mmap_mode="r")[:, indices]
    labels = np.load(ALL / "train_labels.npy")
    mean = np.load(MRMR / "test" / "standardizer_mean.npy")
    std = np.load(MRMR / "test" / "standardizer_std.npy")
    prediction = predict_knn(
        apply_standardizer(train, mean, std), labels,
        apply_standardizer(vector[:, indices], mean, std),
        selection["classifier_k"], selection["classifier_distance"],
    )[0]
    cached_ids = read_json(ALL / "test_ids.json")
    cached_index = cached_ids.index(image_id)
    cached = np.load(ALL / "test_all.npy", mmap_mode="r")[cached_index]
    result = {
        "image_id": image_id,
        "true_label": int(row["label"]),
        "predicted_label": int(prediction),
        "correct": bool(prediction == row["label"]),
        "feature_shape": list(vector.shape),
        "matches_cached_row": bool(np.allclose(vector[0], cached, rtol=1e-5, atol=5e-5)),
        "maximum_cache_difference": float(np.max(np.abs(vector[0] - cached))),
    }
    write_json(RESULTS / "milestone1_tuned_96" / "single_image_test.json", result)
    print(json.dumps(result, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=(
        "handcrafted-test", "build-all", "mrmr", "mrmr-test", "full-summary", "single-image"
    ))
    parser.add_argument("--image-id", default="Abyssinian_201")
    args = parser.parse_args()
    actions = {
        "handcrafted-test": evaluate_handcrafted_test,
        "build-all": build_all,
        "mrmr": run_mrmr,
        "mrmr-test": run_mrmr_test,
        "full-summary": full_summary,
        "single-image": lambda: single_image(args.image_id),
    }
    actions[args.command]()


if __name__ == "__main__":
    main()
