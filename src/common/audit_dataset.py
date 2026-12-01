import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image


def read_list(path):
    """Read official metadata, preserving its original row order."""
    records = {}

    for line_number, line in enumerate(
        path.read_text(encoding="utf-8").splitlines(), 1
    ):
        if not line.strip() or line.lstrip().startswith("#"):
            continue

        fields = line.split()
        if len(fields) != 4:
            raise ValueError(
                f"{path.name}:{line_number}: expected four fields"
            )

        image_id = fields[0]
        if "/" in image_id or "\\" in image_id or "." in image_id:
            raise ValueError(f"Invalid image ID: {image_id}")

        if image_id in records:
            raise ValueError(f"{path.name}: duplicate ID {image_id}")

        class_id, species, breed_id = map(int, fields[1:])

        if not 1 <= class_id <= 37 or species not in (1, 2):
            raise ValueError(f"{image_id}: invalid class/species")

        if not 1 <= breed_id <= (12 if species == 1 else 25):
            raise ValueError(
                f"{image_id}: invalid species-specific breed ID"
            )

        records[image_id] = (class_id, species, breed_id)

    return records


def audit_dataset(root):
    """Inspect metadata and every official image/trimap pair."""
    annotation_dir = root / "annotations"
    names = ("list.txt", "trainval.txt", "test.txt")
    tables = {
        name: read_list(annotation_dir / name)
        for name in names
    }

    combined = tables["list.txt"]
    trainval = tables["trainval.txt"]
    test = tables["test.txt"]

    if set(trainval) & set(test):
        raise ValueError(
            "Official trainval and test contain overlapping IDs"
        )

    if set(combined) != (set(trainval) | set(test)):
        raise ValueError("Official split IDs do not match list.txt")

    for name in ("trainval.txt", "test.txt"):
        if any(
            record != combined[image_id]
            for image_id, record in tables[name].items()
        ):
            raise ValueError(
                f"{name}: metadata differs from list.txt"
            )

        if {record[0] for record in tables[name].values()} != set(
            range(1, 38)
        ):
            raise ValueError(f"{name}: expected all 37 classes")

    expected = {
        "list.txt": 7349,
        "trainval.txt": 3680,
        "test.txt": 3669,
    }
    counts = {
        name: len(table)
        for name, table in tables.items()
    }

    if counts != expected:
        raise ValueError(
            f"Unexpected official counts; investigate: {counts}"
        )

    class_map = {}

    for image_id, (class_id, species, breed_id) in combined.items():
        breed_name = image_id.rsplit("_", 1)[0]
        value = {
            "name": breed_name,
            "species_id": species,
            "species_breed_id": breed_id,
            "label": class_id - 1,
        }

        if class_id in class_map and class_map[class_id] != value:
            raise ValueError(
                f"Inconsistent class metadata: {image_id}"
            )

        class_map[class_id] = value

    if len({value["name"] for value in class_map.values()}) != 37:
        raise ValueError(
            "Breed names do not map one-to-one to the 37 classes"
        )

    report = {
        "schema_version": 1,
        "dataset_root": str(root),
        "official_counts": counts,
        "annotation_sha256": {
            name: hashlib.sha256(
                (annotation_dir / name).read_bytes()
            ).hexdigest()
            for name in names
        },
        "class_map": {
            str(key): class_map[key]
            for key in sorted(class_map)
        },
        "image_policy": (
            "Decode with Pillow, convert to RGB; no EXIF transpose"
        ),
        "trimap_policy": (
            "Preserve raw IDs: "
            "1=pet, 2=background, 3=border/uncertain"
        ),
        "samples": [],
        "errors": [],
        "warnings": [],
    }

    modes = Counter()
    formats = Counter()
    all_mask_values = set()
    total = len(combined)
    processed = 0

    for partition, table in (
        ("trainval", trainval),
        ("test", test),
    ):
        for official_index, (image_id, record) in enumerate(
            table.items()
        ):
            class_id, species, breed_id = record
            image_path = root / "images" / f"{image_id}.jpg"
            mask_path = (
                annotation_dir / "trimaps" / f"{image_id}.png"
            )

            try:
                with Image.open(image_path) as image:
                    image.load()
                    source_mode = image.mode
                    source_format = image.format
                    width, height = image.size
                    rgb = np.asarray(image.convert("RGB"))

                    if (
                        rgb.shape != (height, width, 3)
                        or rgb.dtype != np.uint8
                    ):
                        raise ValueError(
                            "Unexpected RGB shape/dtype"
                        )

                with Image.open(mask_path) as mask:
                    mask.load()
                    mask_size = mask.size
                    values = np.asarray(mask)

                if (
                    mask_size != (width, height)
                    or values.ndim != 2
                ):
                    raise ValueError(
                        "Trimap shape does not match image"
                    )

                unique_values = set(
                    map(int, np.unique(values))
                )

                if not unique_values <= {1, 2, 3}:
                    raise ValueError(
                        f"Invalid trimap labels: {unique_values}"
                    )

                if 1 not in unique_values:
                    report["warnings"].append({
                        "image_id": image_id,
                        "reason": "Trimap contains no pet pixels",
                    })

                modes[source_mode] += 1
                formats[source_format] += 1
                all_mask_values.update(unique_values)

                report["samples"].append({
                    "image_id": image_id,
                    "official_partition": partition,
                    "official_index": official_index,
                    "class_id": class_id,
                    "label": class_id - 1,
                    "species_id": species,
                    "species_breed_id": breed_id,
                    "width": width,
                    "height": height,
                    "source_mode": source_mode,
                    "source_format": source_format,
                    "trimap_values": sorted(unique_values),
                })

            except (OSError, ValueError) as error:
                report["errors"].append({
                    "image_id": image_id,
                    "reason": str(error),
                })

            processed += 1
            if processed % 500 == 0 or processed == total:
                print(
                    f"Checked {processed}/{total}",
                    flush=True,
                )

    report["source_modes"] = dict(modes)
    report["source_formats"] = dict(formats)
    report["trimap_values"] = sorted(all_mask_values)

    report["unlisted_image_ids"] = sorted(
        {
            path.stem
            for path in (root / "images").glob("*.jpg")
        }
        - set(combined)
    )

    report["unlisted_trimap_ids"] = sorted(
        {
            path.stem
            for path in (
                annotation_dir / "trimaps"
            ).glob("*.png")
            if not path.name.startswith("._")
        }
        - set(combined)
    )

    report["ignored_trimap_sidecars"] = sum(
        path.name.startswith("._")
        for path in (
            annotation_dir / "trimaps"
        ).glob("*.png")
    )

    report["passed"] = not report["errors"]
    return report


def main():
    parser = argparse.ArgumentParser(
        description="Audit Oxford-IIIT Pet without changing it."
    )
    parser.add_argument(
        "--dataset-root", type=Path, required=True
    )
    parser.add_argument(
        "--output", type=Path, required=True
    )
    args = parser.parse_args()

    root = args.dataset_root.resolve(strict=True)
    output = args.output.resolve()

    if output == root or root in output.parents:
        parser.error(
            "The audit output must be outside the dataset directory"
        )

    try:
        report = audit_dataset(root)
    except (OSError, ValueError) as error:
        print(f"AUDIT STOPPED: {error}")
        raise SystemExit(1)

    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(report, indent=2) + "\n",
        encoding="utf-8",
    )

    print("Official counts:", report["official_counts"])
    print("Source modes:", report["source_modes"])
    print("Source formats:", report["source_formats"])
    print("Trimap values:", report["trimap_values"])
    print("Unlisted images:", len(report["unlisted_image_ids"]))
    print("Unlisted trimaps:", len(report["unlisted_trimap_ids"]))
    print("Sample errors:", len(report["errors"]))
    print("Annotation warnings:", len(report["warnings"]))
    print("Report:", output)
    print(
        "AUDIT PASSED"
        if report["passed"]
        else "AUDIT FAILED"
    )

    for error in report["errors"][:10]:
        print(error)

    raise SystemExit(0 if report["passed"] else 1)


if __name__ == "__main__":
    main()
