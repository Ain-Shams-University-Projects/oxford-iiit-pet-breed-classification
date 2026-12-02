from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
F = ROOT / "features"

SPLITS = {
    "train": 2944,
    "val": 736,
    "test": 3669,
}

METHODS = {
    "Handcrafted": (
        "handcrafted_final_64/{s}_handcrafted.npy",
        "handcrafted_final_64/{s}_labels.npy",
        2640,
    ),
    "Transformer": (
        "backbone_{s}.npy",
        "backbone_{s}_labels.npy",
        768,
    ),
    "BoVW": (
        "bovw/{s}_bovw_200.npy",
        "bovw/{s}_bovw_labels.npy",
        200,
    ),
    "ALL": (
        "all_features/{s}_all.npy",
        "all_features/{s}_labels.npy",
        3608,
    ),
}

passed = 0
failed = 0

def check(condition, message):
    global passed, failed

    if condition:
        passed += 1
        print("[PASS]", message)
    else:
        failed += 1
        print("[FAIL]", message)


for split, n_samples in SPLITS.items():

    print("\n" + "=" * 65)
    print(split.upper(), "FEATURE VERIFICATION")
    print("=" * 65)

    matrices = {}
    labels = {}

    for method, (xp, yp, dim) in METHODS.items():

        x_path = F / xp.format(s=split)
        y_path = F / yp.format(s=split)

        exists = x_path.is_file() and y_path.is_file()
        check(exists, f"{method}: files exist")

        if not exists:
            continue

        try:
            X = np.load(x_path, allow_pickle=False)
            y = np.load(y_path, allow_pickle=False)
        except Exception as e:
            check(False, f"{method}: loading error: {e}")
            continue

        matrices[method] = X
        labels[method] = y

        check(
            X.shape == (n_samples, dim),
            f"{method}: shape {X.shape}"
        )

        check(
            y.shape == (n_samples,),
            f"{method}: labels shape {y.shape}"
        )

        check(
            np.isfinite(X).all(),
            f"{method}: no NaN or Inf"
        )

        check(
            len(np.unique(y)) == 37,
            f"{method}: 37 breed classes"
        )

        print("       Data type:", X.dtype)
        print("       Memory MB:", round(X.nbytes / 1024**2, 2))

    # Verify consistent labels

    print("\nLABEL ALIGNMENT")

    if "Handcrafted" in labels:

        for method in ["Transformer", "BoVW", "ALL"]:

            if method in labels:
                check(
                    np.array_equal(
                        labels["Handcrafted"],
                        labels[method]
                    ),
                    f"Handcrafted and {method}: matching labels"
                )

    # Verify ALL feature concatenation

    print("\nALL CONCATENATION")

    if all(m in matrices for m in METHODS):

        combined = np.concatenate([
            matrices["Handcrafted"],
            matrices["Transformer"],
            matrices["BoVW"],
        ], axis=1)

        same_shape = (
            combined.shape == matrices["ALL"].shape
        )

        check(same_shape, "ALL concatenation shape")

        check(
            same_shape and np.allclose(
                combined,
                matrices["ALL"],
                rtol=1e-6,
                atol=1e-7
            ),
            "ALL equals concatenated original features"
        )

        del combined

    else:
        check(False, "ALL concatenation cannot be verified")


# Discover feature dictionaries

print("\n" + "=" * 65)
print("FEATURE DICTIONARIES")
print("=" * 65)

dictionaries = sorted(F.rglob("*dictionary*.json"))

check(bool(dictionaries), "Feature dictionaries found")

for path in dictionaries:
    print(path.relative_to(ROOT))


# Final summary

print("\n" + "=" * 65)
print("FINAL VERIFICATION SUMMARY")
print("=" * 65)

print("Passed checks:", passed)
print("Failed checks:", failed)

if failed == 0:
    print("ALL CACHE ARRAY CHECKS PASSED")
else:
    print("SOME CHECKS FAILED - REVIEW REQUIRED")