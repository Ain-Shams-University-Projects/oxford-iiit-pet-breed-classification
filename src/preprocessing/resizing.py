import cv2
import numpy as np


def resize_image(image, size):
    """Direct square resize of intensity images; not for class-label masks."""
    if (
        isinstance(size, (bool, np.bool_))
        or not isinstance(size, (int, np.integer))
        or size < 1
    ):
        raise ValueError(
            "size must be a positive integer"
        )

    size = int(size)
    array = np.asarray(image)

    if (
        array.ndim not in (2, 3)
        or (array.ndim == 3 and array.shape[2] != 3)
        or min(array.shape[:2]) == 0
        or array.dtype.kind not in "uif"
    ):
        raise ValueError(
            "Expected a nonempty numeric grayscale or RGB image"
        )

    array = array.astype(
        np.float64, copy=False
    )

    if (
        not np.all(np.isfinite(array))
        or np.any((array < 0) | (array > 255))
    ):
        raise ValueError(
            "Image values must be finite and within [0, 255]"
        )

    height, width = array.shape[:2]

    interpolation = (
        cv2.INTER_AREA
        if size <= height and size <= width
        else cv2.INTER_LINEAR
    )

    result = cv2.resize(
        array,
        (size, size),
        interpolation=interpolation,
    )

    return np.clip(
        result, 0.0, 255.0
    )
