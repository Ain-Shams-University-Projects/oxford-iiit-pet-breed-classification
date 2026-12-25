"""Compare the three completed initial runs and evaluate frozen checkpoints."""
import csv
from src.common.paths import repository_artifact, require_checkpoint
import hashlib
import json
from time import perf_counter

import numpy as np
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from src.milestone2.classification import convnext, efficientnet, swin
from src.milestone2.common.data import PROJECT_ROOT as ROOT, make_loader

RUNS = ROOT / "results/milestone2/runs"
OUTPUT = ROOT / "results/milestone2/stage05"
LABELS = list(range(37))
MODELS = {"efficientnet_b0": efficientnet, "swin_t": swin, "convnext_tiny": convnext}


def read(path):
    return json.loads(path.read_bytes())


def write_csv(path, header, rows):
    with path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def scores(actual, predicted):
    return accuracy_score(actual, predicted), f1_score(
        actual, predicted, labels=LABELS, average="macro", zero_division=0
    )


def matrix(name, breeds, actual, predicted):
    counts = confusion_matrix(actual, predicted, labels=LABELS)
    write_csv(OUTPUT / f"{name}_confusion.csv", ["actual/predicted", *breeds],
              ([breed, *row] for breed, row in zip(breeds, counts)))


def main():
    protocol = read(ROOT / "configs/milestone2/initial_classification.json")
    frozen = read(ROOT / "milestone2/stage00/frozen_m1_baseline.json")
    manifest = ROOT / "splits/split_manifest.json"
    manifest_hash = digest(manifest)
    class_map = read(manifest)["class_map"]
    ordered_classes = sorted(class_map.values(), key=lambda row: row["label"])
    breeds = [row["name"] for row in ordered_classes]
    if [row["label"] for row in ordered_classes] != LABELS:
        raise ValueError("The frozen manifest must define labels 0 through 36.")
    val = make_loader("val", batch_size=protocol["batch_size"])
    expected_ids = [row["image_id"] for row in val.dataset.records]
    expected_labels = [row["label"] for row in val.dataset.records]
    comparisons = {}
    environment = None
    for name in MODELS:
        directory = RUNS / f"{name}_initial_seed480"
        config = read(directory / "config.json")
        metrics = read(directory / "metrics.json")
        if (config["config"] != protocol or config["manifest_sha256"] != manifest_hash
                or config["class_map"] != class_map or config["parameters"]["frozen"] != 0):
            raise ValueError(f"{name} differs from the shared initial protocol.")
        current = tuple(config[key] for key in ("device", "processor", "torch", "torchvision"))
        if environment is not None and environment != current:
            raise ValueError("Initial timing environments differ.")
        environment = current
        with (directory / "val_predictions.csv").open(newline="", encoding="utf-8") as stream:
            predictions = list(csv.DictReader(stream))
        actual = [int(row["label"]) for row in predictions]
        predicted = [int(row["prediction"]) for row in predictions]
        if [row["image_id"] for row in predictions] != expected_ids or actual != expected_labels:
            raise ValueError(f"{name} VAL prediction order differs from the frozen split.")
        accuracy, macro_f1 = scores(actual, predicted)
        np.testing.assert_allclose([accuracy, macro_f1],
                                   [metrics["val"]["accuracy"], metrics["val"]["macro_f1"]])
        history = read(directory / "history.json")
        if isinstance(history, dict):
            history = history["epochs"]
        best = max(history, key=lambda row: row["val_macro_f1"])
        if best["epoch"] != metrics["best_epoch"]:
            raise ValueError(f"{name} checkpoint is not the first maximum VAL macro-F1.")
        checkpoint = require_checkpoint(repository_artifact(ROOT, metrics["best_checkpoint"]))
        if checkpoint.stat().st_size != metrics["checkpoint_bytes"]:
            raise ValueError(f"{name} checkpoint size differs from the run record.")
        comparisons[name] = (accuracy, macro_f1, config["parameters"]["total"], metrics, checkpoint, predicted)

    classifier = frozen["classifier"]
    baseline_val_path = ROOT / "results/transformer/knn/cosine_k3_val_predictions.npy"
    baseline_val = np.load(baseline_val_path, allow_pickle=False)
    np.testing.assert_allclose(
        scores(expected_labels, baseline_val),
        [classifier["val_accuracy"], classifier["val_macro_f1"]],
    )
    winner = min(comparisons, key=lambda name: (-comparisons[name][1], -comparisons[name][0], name))
    OUTPUT.mkdir(parents=True, exist_ok=False)
    decision = {
        "winner": winner,
        "rule": "Highest full VAL macro-F1, then VAL accuracy, then architecture name.",
        "manifest_sha256": manifest_hash,
        "protocol": protocol,
        "candidates": {
            name: {"val_accuracy": row[0], "val_macro_f1": row[1],
                   "checkpoint": row[3]["best_checkpoint"], "checkpoint_sha256": digest(row[4])}
            for name, row in comparisons.items()
        },
    }
    (OUTPUT / "frozen_val_decision.json").write_text(json.dumps(decision, indent=2), encoding="utf-8")

    torch.set_num_threads(protocol["threads"])
    test = make_loader("test", batch_size=protocol["batch_size"], seed=protocol["seed"])
    test_labels = [row["label"] for row in test.dataset.records]
    test_ids = [row["image_id"] for row in test.dataset.records]
    rows = []
    for name, (accuracy, macro_f1, params, metrics, checkpoint, val_predicted) in comparisons.items():
        matrix(f"{name}_val", breeds, expected_labels, val_predicted)
        model = MODELS[name].build_model(pretrained=False).eval()
        state = torch.load(require_checkpoint(checkpoint), map_location="cpu", weights_only=True)
        model.load_state_dict(state["model"])
        predicted = []
        start = perf_counter()
        with torch.inference_mode():
            for images, _ in test:
                predicted.extend(model(images).argmax(dim=1).tolist())
        test_ms = 1000 * (perf_counter() - start) / len(test_ids)
        write_csv(OUTPUT / f"{name}_test_predictions.csv", ["image_id", "label", "prediction"],
                  zip(test_ids, test_labels, predicted, strict=True))
        matrix(f"{name}_test", breeds, test_labels, predicted)
        timing_scope = ("VAL includes loading, preprocessing, forward, loss and metrics; "
                        "TEST includes loading, preprocessing and forward.")
        if name == "swin_t":
            timing_scope += (" Training time is recorded elapsed time. Epoch 9 includes "
                             "an overnight interruption and the total is not directly comparable.")
        rows.append([name, name == winner, accuracy, macro_f1, *scores(test_labels, predicted),
                     params, metrics["checkpoint_bytes"], metrics["training_seconds"],
                     metrics["inference_ms_per_image"], test_ms,
                     timing_scope])
    baseline_test = frozen["test_metrics_recorded_in_m1"]
    path = ROOT / "results/transformer/test/test_predictions.npy"
    if digest(path) != frozen["source_sha256"][r"results\transformer\test\test_predictions.npy"]:
        raise ValueError("Frozen Milestone 1 TEST predictions have changed.")
    predicted = np.load(path, allow_pickle=False)
    test_scores = scores(test_labels, predicted)
    np.testing.assert_allclose(test_scores, [baseline_test["test_accuracy"], baseline_test["test_macro_f1"]])
    matrix("milestone1_knn_val", breeds, expected_labels, baseline_val)
    matrix("milestone1_knn_test", breeds, test_labels, predicted)
    rows.append(["Milestone 1 frozen Swin embeddings + cosine 3-NN", False,
                 classifier["val_accuracy"], classifier["val_macro_f1"], *test_scores,
                 0, "", "", 1000 * classifier["prediction_seconds"] / len(expected_labels),
                 1000 * baseline_test["prediction_seconds"] / len(test_labels),
                 "Saved Milestone 1 prediction time on cached embeddings; excludes feature extraction. Zero learned K-NN weights; size and fit time unavailable."])
    write_csv(OUTPUT / "table_2_1_initial.csv",
              ["classifier", "deep_winner", "val_accuracy", "val_macro_f1", "test_accuracy",
               "test_macro_f1", "classifier_parameters", "checkpoint_bytes", "training_seconds",
               "val_inference_ms_per_image", "test_inference_ms_per_image", "timing_and_size_scope"],
              rows)


if __name__ == "__main__":
    main()





