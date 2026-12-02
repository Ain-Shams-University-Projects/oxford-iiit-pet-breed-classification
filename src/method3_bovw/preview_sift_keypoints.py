from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from src.common.data_io import (
    load_rgb,
    load_split,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]

OUTPUT_DIRECTORY = (
    PROJECT_ROOT / "results" / "bovw"
)

IMAGE_SIZE = 224
MAX_DISPLAY_KEYPOINTS = 100
EXAMPLE_COUNT = 3


def select_different_breeds(records):
    selected = []
    seen_labels = set()

    for record in records:
        if record["label"] in seen_labels:
            continue

        selected.append(record)
        seen_labels.add(record["label"])

        if len(selected) == EXAMPLE_COUNT:
            break

    return selected


def visualise_keypoints(record):
    image = load_rgb(
        record["image_path"]
    )

    resized = cv2.resize(
        image,
        (IMAGE_SIZE, IMAGE_SIZE),
        interpolation=cv2.INTER_AREA,
    )

    grayscale = cv2.cvtColor(
        resized,
        cv2.COLOR_RGB2GRAY,
    )

    sift = cv2.SIFT_create()

    keypoints = sift.detect(
        grayscale,
        None,
    )

    keypoints = sorted(
        keypoints,
        key=lambda keypoint: (
            keypoint.response
        ),
        reverse=True,
    )

    displayed = keypoints[
        :MAX_DISPLAY_KEYPOINTS
    ]

    visualisation = cv2.drawKeypoints(
        resized,
        displayed,
        None,
        color=(255, 80, 30),
        flags=(
            cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS
        ),
    )

    return (
        visualisation,
        len(keypoints),
        len(displayed),
    )


def main():
    records = load_split(
        PROJECT_ROOT,
        "train",
    )

    examples = select_different_breeds(
        records
    )

    figure, axes = plt.subplots(
        1,
        len(examples),
        figsize=(14, 5),
    )

    for axis, record in zip(
        axes,
        examples,
    ):
        image, total, displayed = (
            visualise_keypoints(record)
        )

        breed = (
            record["image_id"]
            .rsplit("_", 1)[0]
            .replace("_", " ")
        )

        axis.imshow(image)

        axis.set_title(
            f"{breed}\n"
            f"{displayed} strongest of "
            f"{total} keypoints"
        )

        axis.axis("off")

    figure.suptitle(
        "OpenCV SIFT keypoint examples at 224 x 224"
    )

    figure.tight_layout()

    OUTPUT_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path = (
        OUTPUT_DIRECTORY
        / "sift_keypoint_examples.png"
    )

    figure.savefig(
        output_path,
        dpi=220,
        bbox_inches="tight",
    )

    plt.close(figure)

    print("Saved:", output_path)


if __name__ == "__main__":
    main()