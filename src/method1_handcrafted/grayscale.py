import numpy as np


def grayscale_image(image):
    """Fresh float64 grayscale on scale 0-255."""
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

    array = array.astype(np.float64)

    if (
        not np.isfinite(array).all()
        or np.any((array < 0) | (array > 255))
    ):
        raise ValueError(
            "Image values must be finite and within [0, 255]"
        )

    if array.ndim == 3:
        array = (
            0.299 * array[..., 0]
            + 0.587 * array[..., 1]
            + 0.114 * array[..., 2]
        )

    return np.clip(array, 0.0, 255.0)
