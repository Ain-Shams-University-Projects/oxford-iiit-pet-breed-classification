import csv
import json
from pathlib import Path


RESULT_ROOT = Path(
    "results/preprocessing/ablation"
)

OUTPUT_PATH = Path(
    "results/preprocessing/ablation_summary.csv"
)

BASELINE_128_PATH = Path(
    "results/handcrafted_baseline_128/one_nn/metrics.json"
)


def main():
    rows = []

    # Read preprocessing ablation results.
    for metrics_path in RESULT_ROOT.glob(
        "*/metrics.json"
    ):
        metrics = json.loads(
            metrics_path.read_text(
                encoding="utf-8"
            )
        )

        config = metrics["configuration"]

        rows.append({
            "configuration": config["name"],
            "size": config["size"],
            "filter": config["filter"],
            "contrast": config["contrast"],
            "normalise": config["normalize"],
            "feature_count": metrics["feature_count"],
            "val_accuracy": metrics["val_accuracy"],
            "val_macro_f1": metrics["val_macro_f1"],
        })

    # The original 128 baseline is stored separately.
    baseline_metrics = json.loads(
        BASELINE_128_PATH.read_text(
            encoding="utf-8"
        )
    )

    baseline_result = next(
        result
        for result in baseline_metrics
        if result["feature_set"] == "all_handcrafted"
    )

    rows.append({
        "configuration": "baseline_128",
        "size": 128,
        "filter": "none",
        "contrast": "none",
        "normalise": False,
        "feature_count": baseline_result["feature_count"],
        "val_accuracy": baseline_result["val_accuracy"],
        "val_macro_f1": baseline_result["val_macro_f1"],
    })

    if not rows:
        raise ValueError(
            "No preprocessing results were found"
        )

    # Highest VAL accuracy appears first.
    rows.sort(
        key=lambda row: row["val_accuracy"],
        reverse=True,
    )

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with OUTPUT_PATH.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=rows[0].keys(),
        )

        writer.writeheader()
        writer.writerows(rows)

    print("Preprocessing results:")
    print()

    for row in rows:
        print(
            row["configuration"],
            "accuracy:",
            round(row["val_accuracy"], 4),
            "macro-F1:",
            round(row["val_macro_f1"], 4),
        )

    print()
    print(
        "Best configuration:",
        rows[0]["configuration"],
    )
    print(
        "Summary saved to:",
        OUTPUT_PATH,
    )


if __name__ == "__main__":
    main()
