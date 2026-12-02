"""Build Milestone 1 Tables 1.1-1.5 from saved experiment artefacts."""

import csv
import json
import platform
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"
FEATURES = ROOT / "features"
OUTPUT = RESULTS / "milestone1" / "tables"
VAL_COUNT = 736
TEST_COUNT = 3669


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_csv(name, rows, fieldnames=None):
    if not rows:
        raise ValueError(f"No rows for {name}")
    path = OUTPUT / name
    fields = fieldnames or list(rows[0])
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    print(f"{name}: {len(rows)} rows")


def table_1_1():
    rows = []
    ablation = RESULTS / "preprocessing" / "ablation"
    for metrics_path in sorted(ablation.glob("*/metrics.json")):
        metrics = read_json(metrics_path)
        config = metrics["configuration"]
        train_count = metrics["train_shape"][0]
        val_count = metrics["val_shape"][0]
        extraction_total = (
            metrics["extraction_seconds"]["train"]
            + metrics["extraction_seconds"]["val"]
        )
        rows.append({
            "configuration": config["name"],
            "size": config["size"],
            "filter": config["filter"],
            "contrast": config["contrast"],
            "intensity_normalisation": config["normalize"],
            "feature_count": metrics["feature_count"],
            "val_accuracy": metrics["val_accuracy"],
            "val_macro_f1": metrics["val_macro_f1"],
            "extraction_seconds_per_image": extraction_total / (train_count + val_count),
            "prediction_seconds_per_val_image": metrics["prediction_seconds"] / val_count,
            "selected": config["name"] == "baseline_64",
        })
    rows.sort(key=lambda row: row["val_accuracy"], reverse=True)
    write_csv("table_1_1_preprocessing.csv", rows)


def method1_records():
    val_1nn = {
        row["feature_set"]: row
        for row in read_json(
            RESULTS / "handcrafted_final_64" / "one_nn" / "metrics.json"
        )
    }
    val_knn = read_json(
        RESULTS / "handcrafted_final_64" / "knn" / "selected_by_val.json"
    )
    test_rows = read_json(
        RESULTS / "handcrafted_final_64" / "test" / "metrics.json"
    )
    output = []
    for feature_set, one in val_1nn.items():
        test_1nn = next(
            row for row in test_rows
            if row["feature_set"] == feature_set and row["classifier"] == "1-NN"
        )
        test_knn = next(
            row for row in test_rows
            if row["feature_set"] == feature_set and row["classifier"] == "K-NN"
        )
        chosen = val_knn[feature_set]
        output.append({
            "feature_set": feature_set,
            "feature_count": one["feature_count"],
            "val_1nn_accuracy": one["val_accuracy"],
            "val_1nn_macro_f1": one["val_macro_f1"],
            "test_1nn_accuracy": test_1nn["test_accuracy"],
            "test_1nn_macro_f1": test_1nn["test_macro_f1"],
            "selected_knn_k": chosen["k"],
            "selected_knn_distance": chosen["distance"],
            "val_knn_accuracy": chosen["val_accuracy"],
            "val_knn_macro_f1": chosen["val_macro_f1"],
            "test_knn_accuracy": test_knn["test_accuracy"],
            "test_knn_macro_f1": test_knn["test_macro_f1"],
            "confusion_matrix": f"confusion_method_1_{feature_set}.png",
        })
    return output


def table_1_2():
    rows = method1_records()
    missing_1nn = {
        row["feature_set"]: row
        for row in read_json(
            RESULTS / "milestone1" / "one_nn_test" / "metrics.json"
        )
    }

    transformer_one_val = read_json(RESULTS / "transformer" / "val_metrics_1nn.json")
    transformer_knn_val = read_json(RESULTS / "transformer" / "knn" / "selected_by_val.json")
    transformer_knn_test = read_json(RESULTS / "transformer" / "test" / "metrics.json")
    rows.append({
        "feature_set": "transformer",
        "feature_count": 768,
        "val_1nn_accuracy": transformer_one_val["val_accuracy"],
        "val_1nn_macro_f1": transformer_one_val["val_macro_f1"],
        "test_1nn_accuracy": missing_1nn["transformer"]["test_accuracy"],
        "test_1nn_macro_f1": missing_1nn["transformer"]["test_macro_f1"],
        "selected_knn_k": transformer_knn_val["k"],
        "selected_knn_distance": transformer_knn_val["distance"],
        "val_knn_accuracy": transformer_knn_val["val_accuracy"],
        "val_knn_macro_f1": transformer_knn_val["val_macro_f1"],
        "test_knn_accuracy": transformer_knn_test["test_accuracy"],
        "test_knn_macro_f1": transformer_knn_test["test_macro_f1"],
        "confusion_matrix": "confusion_transformer.png",
    })

    bovw_val_1nn = next(
        row for row in read_json(
            RESULTS / "bovw" / "vocabulary_selection" / "metrics.json"
        ) if row["vocabulary_size"] == 200
    )
    bovw_knn_val = read_json(RESULTS / "bovw" / "knn" / "selected_by_val.json")
    bovw_knn_test = read_json(RESULTS / "bovw" / "test" / "metrics.json")
    rows.append({
        "feature_set": "bovw",
        "feature_count": 200,
        "val_1nn_accuracy": bovw_val_1nn["val_accuracy"],
        "val_1nn_macro_f1": bovw_val_1nn["val_macro_f1"],
        "test_1nn_accuracy": missing_1nn["bovw"]["test_accuracy"],
        "test_1nn_macro_f1": missing_1nn["bovw"]["test_macro_f1"],
        "selected_knn_k": bovw_knn_val["k"],
        "selected_knn_distance": bovw_knn_val["distance"],
        "val_knn_accuracy": bovw_knn_val["val_accuracy"],
        "val_knn_macro_f1": bovw_knn_val["val_macro_f1"],
        "test_knn_accuracy": bovw_knn_test["test_accuracy"],
        "test_knn_macro_f1": bovw_knn_test["test_macro_f1"],
        "confusion_matrix": "confusion_bovw.png",
    })

    all_val = read_json(RESULTS / "milestone1" / "all" / "val_grid.json")
    all_1nn = next(row for row in all_val if row["classifier"] == "1-NN")
    all_knn_val = read_json(RESULTS / "milestone1" / "all" / "selected_by_val.json")
    all_test = read_json(RESULTS / "milestone1" / "all" / "test" / "metrics.json")
    all_test_1nn = next(row for row in all_test if row["classifier"] == "1-NN")
    all_test_knn = next(row for row in all_test if row["classifier"] == "K-NN")
    rows.append({
        "feature_set": "ALL",
        "feature_count": 3608,
        "val_1nn_accuracy": all_1nn["val_accuracy"],
        "val_1nn_macro_f1": all_1nn["val_macro_f1"],
        "test_1nn_accuracy": all_test_1nn["test_accuracy"],
        "test_1nn_macro_f1": all_test_1nn["test_macro_f1"],
        "selected_knn_k": all_knn_val["k"],
        "selected_knn_distance": all_knn_val["distance"],
        "val_knn_accuracy": all_knn_val["val_accuracy"],
        "val_knn_macro_f1": all_knn_val["val_macro_f1"],
        "test_knn_accuracy": all_test_knn["test_accuracy"],
        "test_knn_macro_f1": all_test_knn["test_macro_f1"],
        "confusion_matrix": "confusion_all.png",
    })
    write_csv("table_1_2_feature_sets.csv", rows)


def grid_sources():
    hc_path = RESULTS / "handcrafted_final_64" / "knn" / "val_grid.json"
    groups = []
    hc_rows = read_json(hc_path)
    for feature_set in ("colour", "lbp", "glcm", "hog", "pooled_hog", "all_handcrafted"):
        groups.append((feature_set, [r for r in hc_rows if r["feature_set"] == feature_set]))
    groups.extend([
        ("transformer", read_json(RESULTS / "transformer" / "knn" / "val_grid.json")),
        ("bovw", read_json(RESULTS / "bovw" / "knn" / "val_grid.json")),
        ("ALL", [
            r for r in read_json(RESULTS / "milestone1" / "all" / "val_grid.json")
            if r["classifier"] == "K-NN"
        ]),
    ])
    return groups


def selected_settings():
    hc = read_json(RESULTS / "handcrafted_final_64" / "knn" / "selected_by_val.json")
    selected = {name: (row["distance"], row["k"]) for name, row in hc.items()}
    for name, path in (
        ("transformer", RESULTS / "transformer" / "knn" / "selected_by_val.json"),
        ("bovw", RESULTS / "bovw" / "knn" / "selected_by_val.json"),
        ("ALL", RESULTS / "milestone1" / "all" / "selected_by_val.json"),
    ):
        row = read_json(path)
        selected[name] = (row["distance"], row["k"])
    return selected


def table_1_3():
    selected = selected_settings()
    rows = []
    for feature_set, grid in grid_sources():
        for row in grid:
            rows.append({
                "feature_set": feature_set,
                "feature_count": row.get(
                    "feature_count",
                    row.get("vocabulary_size"),
                ),
                "distance": row["distance"],
                "k": row["k"],
                "val_accuracy": row["val_accuracy"],
                "val_macro_f1": row["val_macro_f1"],
                "prediction_seconds": row["prediction_seconds"],
                "selected": selected[feature_set] == (row["distance"], row["k"]),
            })
    write_csv("table_1_3_knn_grid.csv", rows)


def table_1_4():
    rows = read_json(RESULTS / "milestone1" / "mrmr" / "val_metrics.json")
    chosen = read_json(RESULTS / "milestone1" / "mrmr" / "selected_by_val.json")
    test = read_json(RESULTS / "milestone1" / "mrmr" / "test" / "metrics.json")
    output = []
    for row in rows:
        is_selected = row["selected_feature_count"] == chosen["selected_feature_count"]
        output.append({
            **row,
            "selected_by_val": is_selected,
            "test_accuracy": test["test_accuracy"] if is_selected else "",
            "test_macro_f1": test["test_macro_f1"] if is_selected else "",
        })
    write_csv("table_1_4_mrmr.csv", output)


def matrix_storage_row(method, path, feature_count, extraction_s_per_image, prediction_s, notes):
    path = Path(path)
    return {
        "category": "feature_method",
        "configuration": method,
        "feature_count": feature_count,
        "extraction_seconds_per_image": extraction_s_per_image,
        "matrix_storage_bytes": path.stat().st_size,
        "bytes_per_feature_vector": path.stat().st_size / TEST_COUNT,
        "selection_seconds": "",
        "prediction_seconds_per_image": prediction_s / TEST_COUNT,
        "hardware": f"{platform.platform()} | {platform.processor()}",
        "notes": notes,
    }


def table_1_5():
    rows = []
    with (FEATURES / "handcrafted_final_64" / "cost_summary.csv").open(
        newline="", encoding="utf-8"
    ) as stream:
        costs = list(csv.DictReader(stream))
    included = {
        "io_s", "preprocessing_s", "colour_s", "lbp_s",
        "glcm_s", "hog_s", "pooled_incremental_s",
    }
    hc_seconds = sum(
        float(row["mean_seconds_per_image"])
        for row in costs if row["split"] == "test" and row["component"] in included
    )
    hc_test = next(
        row for row in read_json(RESULTS / "handcrafted_final_64" / "test" / "metrics.json")
        if row["feature_set"] == "all_handcrafted" and row["classifier"] == "K-NN"
    )
    rows.append(matrix_storage_row(
        "all_handcrafted", FEATURES / "handcrafted_final_64" / "test_handcrafted.npy",
        2640, hc_seconds, hc_test["prediction_seconds"], "Serial measured component timings",
    ))

    transformer_meta = read_json(FEATURES / "backbone_test_metadata.json")
    transformer_test = read_json(RESULTS / "transformer" / "test" / "metrics.json")
    rows.append(matrix_storage_row(
        "transformer", FEATURES / "backbone_test.npy", 768,
        transformer_meta["seconds_per_image"], transformer_test["prediction_seconds"],
        "Frozen Swin-Tiny on CPU, batch size 16",
    ))

    bovw_meta = read_json(FEATURES / "bovw" / "test_bovw_metadata.json")
    bovw_test = read_json(RESULTS / "bovw" / "test" / "metrics.json")
    rows.append(matrix_storage_row(
        "bovw", FEATURES / "bovw" / "test_bovw_200.npy", 200,
        bovw_meta["elapsed_seconds"] / TEST_COUNT, bovw_test["prediction_seconds"],
        "SIFT extraction plus assignment to selected 200-word vocabulary",
    ))

    all_meta = read_json(FEATURES / "all_features" / "metadata.json")
    all_test = next(
        row for row in read_json(RESULTS / "milestone1" / "all" / "test" / "metrics.json")
        if row["classifier"] == "K-NN"
    )
    rows.append(matrix_storage_row(
        "ALL", FEATURES / "all_features" / "test_all.npy", 3608,
        all_meta["splits"]["test"]["elapsed_seconds"] / TEST_COUNT,
        all_test["prediction_seconds"], "Concatenation cost only; source extraction costs reported separately",
    ))

    mrmr_test = read_json(RESULTS / "milestone1" / "mrmr" / "test" / "metrics.json")
    for row in read_json(RESULTS / "milestone1" / "mrmr" / "val_metrics.json"):
        rows.append({
            "category": "mrmr_selection",
            "configuration": f"mrmr_k{row['selected_feature_count']}",
            "feature_count": row["selected_feature_count"],
            "extraction_seconds_per_image": "",
            "matrix_storage_bytes": "",
            "bytes_per_feature_vector": row["selected_feature_count"] * 8,
            "selection_seconds": row["selection_seconds"],
            "prediction_seconds_per_image": (
                mrmr_test["prediction_seconds"] / TEST_COUNT
                if row["selected_feature_count"] == mrmr_test["selected_feature_count"] else ""
            ),
            "hardware": f"{platform.platform()} | {platform.processor()}",
            "notes": "TRAIN-only mrmr-selection 0.2.8; F-statistic / mean absolute Pearson redundancy",
        })

    for feature_set, grid in grid_sources():
        for row in grid:
            rows.append({
                "category": "knn_val_prediction",
                "configuration": f"{feature_set}_{row['distance']}_k{row['k']}",
                "feature_count": row.get(
                    "feature_count",
                    row.get("vocabulary_size"),
                ),
                "extraction_seconds_per_image": "",
                "matrix_storage_bytes": "",
                "bytes_per_feature_vector": row.get(
                    "feature_count",
                    row.get("vocabulary_size"),
                ) * 8,
                "selection_seconds": "",
                "prediction_seconds_per_image": row["prediction_seconds"] / VAL_COUNT,
                "hardware": f"{platform.platform()} | {platform.processor()}",
                "notes": "VAL prediction timing",
            })
    write_csv("table_1_5_cost.csv", rows)


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    table_1_1()
    table_1_2()
    table_1_3()
    table_1_4()
    table_1_5()
    print(f"Tables saved to: {OUTPUT}")


if __name__ == "__main__":
    main()
