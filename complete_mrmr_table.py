import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.common.metrics import macro_f1_score
from src.common.nearest_neighbors import (
    fit_standardizer,
    apply_standardizer,
    predict_knn,
)

# ==========================================
# 1. Project paths
# ==========================================

ROOT = Path(__file__).resolve().parent

FEATURE_DIR = ROOT / "features" / "all_features"
MRMR_DIR = ROOT / "results" / "milestone1" / "mrmr"
TABLE_DIR = ROOT / "results" / "milestone1" / "tables"

# ==========================================
# 2. Load original features and labels
# ==========================================

X_train = np.load(FEATURE_DIR / "train_all.npy")
X_test = np.load(FEATURE_DIR / "test_all.npy")

y_train = np.load(FEATURE_DIR / "train_labels.npy")
y_test = np.load(FEATURE_DIR / "test_labels.npy")

assert X_train.shape == (2944, 3608)
assert X_test.shape == (3669, 3608)
assert len(y_train) == len(X_train)
assert len(y_test) == len(X_test)

print("TRAIN shape:", X_train.shape)
print("TEST shape:", X_test.shape)

# ==========================================
# 3. Load previously selected configuration
# ==========================================

selection = json.loads(
    (MRMR_DIR / "selected_by_val.json")
    .read_text(encoding="utf-8")
)

K = selection["classifier_k"]
DISTANCE = selection["classifier_distance"]

print("K:", K)
print("Distance:", DISTANCE)
print(
    "Selected feature count:",
    selection["selected_feature_count"]
)

# ==========================================
# 4. Evaluate saved feature subsets
# ==========================================

results = []

for n_features in [20, 50, 100]:

    print(f"\nEvaluating {n_features} features...")

    indices = np.load(
        MRMR_DIR / f"k{n_features}_selected_indices.npy"
    )

    assert indices.shape == (n_features,)
    assert np.all(indices >= 0)
    assert np.all(indices < X_train.shape[1])
    assert len(np.unique(indices)) == n_features

    train_selected = X_train[:, indices]
    test_selected = X_test[:, indices]

    # Fit standardization on TRAIN only
    mean, std = fit_standardizer(train_selected)

    train_scaled = apply_standardizer(
        train_selected, mean, std
    )

    test_scaled = apply_standardizer(
        test_selected, mean, std
    )

    # Use the original K-NN implementation
    predictions = predict_knn(
        train_scaled,
        y_train,
        test_scaled,
        k=K,
        distance=DISTANCE,
    )

    accuracy = float(np.mean(predictions == y_test))

    macro_f1 = float(
        macro_f1_score(y_test, predictions)
    )

    results.append({
        "selected_features": n_features,
        "test_accuracy": accuracy,
        "test_macro_f1": macro_f1,
        "correct_predictions": int(
            np.sum(predictions == y_test)
        ),
        "k": K,
        "distance": DISTANCE,
    })

    print(f"TEST Accuracy: {accuracy * 100:.4f}%")
    print(f"TEST Macro-F1: {macro_f1 * 100:.4f}%")

# ==========================================
# 5. Display and save results
# ==========================================

df = pd.DataFrame(results)

print("\n" + "=" * 65)
print("FINAL mRMR TEST RESULTS")
print("=" * 65)

print(df.to_string(index=False))

output_path = TABLE_DIR / "mrmr_test_complete.csv"

df.to_csv(output_path, index=False)

print("\nResults saved to:")
print(output_path)

print("\nOriginal tables have not been modified.")
# ==========================================
# 6. Update official Table 1.4
# ==========================================

table_path = TABLE_DIR / "table_1_4_mrmr.csv"
backup_path = TABLE_DIR / "table_1_4_mrmr_backup.csv"

table = pd.read_csv(table_path)
new_results = pd.read_csv(
    TABLE_DIR / "mrmr_test_complete.csv"
)

# Backup original table
if not backup_path.exists():
    table.to_csv(backup_path, index=False)

# Update missing TEST results only
for n in [20, 50]:

    mask = table["selected_feature_count"] == n

    row = new_results.loc[
        new_results["selected_features"] == n
    ].iloc[0]

    table.loc[mask, "test_accuracy"] = row["test_accuracy"]
    table.loc[mask, "test_macro_f1"] = row["test_macro_f1"]

# Validate completeness
assert table["test_accuracy"].notna().all()
assert table["test_macro_f1"].notna().all()
assert table.loc[
    table["selected_by_val"] == True,
    "selected_feature_count"
].tolist() == [100]

# Save updated official table
table.to_csv(table_path, index=False)

print("\nOFFICIAL TABLE 1.4 UPDATED SUCCESSFULLY\n")

print(table[[
    "selected_feature_count",
    "val_accuracy",
    "val_macro_f1",
    "test_accuracy",
    "test_macro_f1",
    "selection_seconds",
    "method_distribution",
    "selected_by_val"
]].to_string(index=False))