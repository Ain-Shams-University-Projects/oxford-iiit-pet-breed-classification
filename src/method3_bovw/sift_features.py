import cv2
import numpy as np


SIFT_DIMENSION = 128
IMAGE_SIZE = 224


def extract_sift_descriptors(
    image,
    max_descriptors=None,
):
    """Return SIFT descriptors from one RGB image."""

    array = np.asarray(image)

    if (
        array.ndim != 3
        or array.shape[2] != 3
        or array.dtype != np.uint8
    ):
        raise ValueError(
            "Expected a uint8 RGB image"
        )

    if (
        max_descriptors is not None
        and (
            isinstance(max_descriptors, bool)
            or not isinstance(max_descriptors, int)
            or max_descriptors < 1
        )
    ):
        raise ValueError(
            "max_descriptors must be positive"
        )

    resized = cv2.resize(
        array,
        (IMAGE_SIZE, IMAGE_SIZE),
        interpolation=cv2.INTER_AREA,
    )

    grayscale = cv2.cvtColor(
        resized,
        cv2.COLOR_RGB2GRAY,
    )

    sift = cv2.SIFT_create()

    keypoints, descriptors = (
        sift.detectAndCompute(
            grayscale,
            None,
        )
    )

    if descriptors is None:
        return np.empty(
            (0, SIFT_DIMENSION),
            dtype=np.float32,
        )

    descriptors = descriptors.astype(
        np.float32,
        copy=False,
    )

    if max_descriptors is not None:
        responses = np.array(
            [
                keypoint.response
                for keypoint in keypoints
            ],
            dtype=np.float32,
        )

        strongest = np.argsort(
            -responses,
            kind="stable",
        )[:max_descriptors]

        descriptors = descriptors[strongest]

    if (
        descriptors.ndim != 2
        or descriptors.shape[1] != SIFT_DIMENSION
        or not np.isfinite(descriptors).all()
    ):
        raise ValueError(
            "Invalid SIFT descriptors"
        )

    return descriptors
