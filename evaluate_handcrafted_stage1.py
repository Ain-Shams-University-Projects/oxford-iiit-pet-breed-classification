from pathlib import Path
import json
import numpy as np

from src.common.metrics import macro_f1_score
from src.common.nearest_neighbors import (
    fit_standardizer,
    apply_standardizer,
    predict_knn,
)

ROOT = Path(__file__).resolve().parent

FEATURE_DIR = ROOT / "features" / "handcrafted_final_64"

# 1. Load cached features

X_train = np.load(FEATURE_DIR / "train_handcrafted.npy")
X_val = np.load(FEATURE_DIR / "val_handcrafted.npy")
X_test = np.load(FEATURE_DIR / "test_handcrafted.npy")

y_train = np.load(FEATURE_DIR / "train_labels.npy")
y_val = np.load(FEATURE_DIR / "val_labels.npy")
y_test = np.load(FEATURE_DIR / "test_labels.npy")

assert X_train.shape == (2944, 2640)
assert X_val.shape == (736, 2640)
assert X_test.shape == (3669, 2640)

# 2. Standardization fitted on TRAIN only

mean, std = fit_standardizer(X_train)

X_train = apply_standardizer(X_train, mean, std)
X_val = apply_standardizer(X_val, mean, std)
X_test = apply_standardizer(X_test, mean, std)

# 3. Stage 1 feature family weighting

families = {
    "colour":     (90, 2),
    "lbp":        (170, 2),
    "glcm":       (40, 2),
    "hog":        (1764, 1),
    "pooled_hog": (576, 1),
}

weights = np.concatenate([
    np.full(dim, weight / np.sqrt(dim))
    for dim, weight in families.values()
])

assert len(weights) == 2640

X_train = X_train * weights
X_val = X_val * weights
X_test = X_test * weights

# 4. Evaluate the fixed Stage 1 configuration

K = 3
DISTANCE = "cosine"

results = {
    "stage": 1,
    "resolution": 64,
    "feature_count": 2640,
    "family_weights": [2, 2, 2, 1, 1],
    "k": K,
    "distance": DISTANCE,
}

for split, X, y in [
    ("val", X_val, y_val),
    ("test", X_test, y_test),
]:

    predictions = predict_knn(
        X_train,
        y_train,
        X,
        k=K,
        distance=DISTANCE,
    )

    accuracy = float(np.mean(predictions == y))
    macro_f1 = float(macro_f1_score(y, predictions))

    results[f"{split}_accuracy"] = accuracy
    results[f"{split}_macro_f1"] = macro_f1
    results[f"{split}_correct"] = int(
        np.sum(predictions == y)
    )

    print(f"\n{split.upper()} RESULTS")
    print(f"Accuracy: {accuracy * 100:.4f}%")
    print(f"Macro-F1: {macro_f1 * 100:.4f}%")
    print(f"Correct: {np.sum(predictions == y)}/{len(y)}")

    # Verify reproduction of Stage 1
    if split == "val":
        assert np.isclose(accuracy, 0.1875), (
            "Stage 1 VAL mismatch. "
            "Check original feature order and weighting."
        )

# 5. Save results separately

output_dir = ROOT / "results" / "handcrafted_stage1_test"
output_dir.mkdir(parents=True, exist_ok=True)

output_path = output_dir / "metrics.json"

output_path.write_text(
    json.dumps(results, indent=4),
    encoding="utf-8",
)

print("\nResults saved to:", output_path)
print("\nOriginal project results were not modified.")