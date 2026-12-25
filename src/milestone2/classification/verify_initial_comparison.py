"""Verify Stage 05 artifacts using saved predictions without running inference."""
import csv

import numpy as np
from sklearn.metrics import confusion_matrix

from src.common.paths import repository_artifact, require_checkpoint

from src.milestone2.classification.run_initial_comparison import (
    LABELS, MODELS, OUTPUT, ROOT, RUNS, digest, read, scores,
)


def csv_rows(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def check_matrix(name, breeds, actual, predicted):
    path = OUTPUT / f"{name}_confusion.csv"
    with path.open(newline="", encoding="utf-8") as stream:
        header, *rows = list(csv.reader(stream))
    assert header == ["actual/predicted", *breeds], path
    assert [row[0] for row in rows] == breeds, path
    np.testing.assert_array_equal(
        [[int(count) for count in row[1:]] for row in rows],
        confusion_matrix(actual, predicted, labels=LABELS),
        err_msg=str(path),
    )


def main():
    manifest = ROOT / "splits/split_manifest.json"
    decision = read(OUTPUT / "frozen_val_decision.json")
    assert digest(manifest) == decision["manifest_sha256"]
    classes = read(manifest)["class_map"].values()
    breeds = [row["name"] for row in sorted(classes, key=lambda row: row["label"])]
    candidates = decision["candidates"]
    assert set(candidates) == set(MODELS)
    winner = min(candidates, key=lambda name: (
        -candidates[name]["val_macro_f1"], -candidates[name]["val_accuracy"], name
    ))
    assert winner == decision["winner"]
    table = csv_rows(OUTPUT / "table_2_1_initial.csv")
    assert len(table) == 4
    assert [row["classifier"] for row in table if row["deep_winner"] == "True"] == [winner]
    for row in table:
        name = row["classifier"]
        deep = name in MODELS
        if deep:
            candidate = candidates[name]
            checkpoint = require_checkpoint(repository_artifact(ROOT, candidate["checkpoint"]))
            assert digest(checkpoint) == candidate["checkpoint_sha256"]
            assert checkpoint.stat().st_size == int(row["checkpoint_bytes"])
            config = read(RUNS / f"{name}_initial_seed480" / "config.json")
            assert int(row["classifier_parameters"]) == config["parameters"]["total"]
        for split in ("val", "test"):
            actual = np.load(ROOT / f"splits/{split}_labels.npy", allow_pickle=False)
            ids = read(ROOT / f"splits/{split}_ids.json")
            if deep:
                folder = RUNS / f"{name}_initial_seed480" if split == "val" else OUTPUT
                filename = "val_predictions.csv" if split == "val" else f"{name}_test_predictions.csv"
                predictions = csv_rows(folder / filename)
                np.testing.assert_array_equal([item["image_id"] for item in predictions], ids)
                np.testing.assert_array_equal([int(item["label"]) for item in predictions], actual)
                predicted = [int(item["prediction"]) for item in predictions]
            else:
                filename = ("knn/cosine_k3_val_predictions.npy" if split == "val"
                            else "test/test_predictions.npy")
                predicted = np.load(ROOT / "results/transformer" / filename, allow_pickle=False)
            assert set(predicted) <= set(LABELS)
            np.testing.assert_allclose(
                scores(actual, predicted),
                [float(row[f"{split}_accuracy"]), float(row[f"{split}_macro_f1"])],
            )
            matrix_model = name if deep else "milestone1_knn"
            check_matrix(f"{matrix_model}_{split}", breeds, actual, predicted)
    print(f"Verified four classifiers, eight ordered 37-breed matrices, and the frozen winner: {winner}.")


if __name__ == "__main__":
    main()
