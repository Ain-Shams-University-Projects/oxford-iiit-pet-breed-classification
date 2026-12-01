import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.signal import convolve2d


def _validate_size(kernel_size):
    if (
        isinstance(kernel_size, (bool, np.bool_))
        or not isinstance(kernel_size, (int, np.integer))
        or kernel_size < 1
        or kernel_size % 2 == 0
    ):
        raise ValueError(
            "kernel_size must be a positive odd integer"
        )

    return int(kernel_size)


def _as_float_image(image):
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

    array = array.astype(np.float64, copy=False)

    if (
        not np.all(np.isfinite(array))
        or np.any((array < 0) | (array > 255))
    ):
        raise ValueError(
            "Image values must be finite and within [0, 255]"
        )

    return array


def _padded_channels(image, kernel_size):
    channels = (
        image[..., None] if image.ndim == 2
        else image
    )
    radius = kernel_size // 2

    padded = np.pad(
        channels,
        ((radius, radius), (radius, radius), (0, 0)),
        mode="reflect",
    )

    return channels, padded


def _apply_kernel(image, kernel):
    channels, padded = _padded_channels(
        image, kernel.shape[0]
    )
    result = np.empty(
        channels.shape, dtype=np.float64
    )

    for channel in range(channels.shape[2]):
        result[..., channel] = convolve2d(
            padded[..., channel],
            kernel,
            mode="valid",
        )

    # Nonnegative, normalized kernels preserve the input range.
    # Clip possible floating-point roundoff without integer rounding.
    np.clip(result, 0.0, 255.0, out=result)

    return (
        result[..., 0] if image.ndim == 2
        else result
    )


def mean_filter(image, kernel_size=3):
    """Spatial mean, independently per channel, with reflect padding."""
    size = _validate_size(kernel_size)
    image = _as_float_image(image)

    kernel = np.full(
        (size, size),
        1.0 / (size * size),
        dtype=np.float64,
    )

    return _apply_kernel(image, kernel)


def gaussian_kernel(kernel_size=3, sigma=1.0):
    """Construct and normalize a finite, square Gaussian kernel."""
    size = _validate_size(kernel_size)

    if (
        isinstance(sigma, (bool, np.bool_))
        or not isinstance(
            sigma, (int, float, np.integer, np.floating)
        )
        or not np.isfinite(sigma)
        or sigma <= 0
    ):
        raise ValueError(
            "sigma must be a finite positive number"
        )

    coordinates = (
        np.arange(size, dtype=np.float64) - size // 2
    )

    with np.errstate(over="ignore", under="ignore"):
        weights = np.exp(
            -0.5 * (coordinates / float(sigma)) ** 2
        )

    kernel = np.outer(weights, weights)

    return kernel / kernel.sum()


def gaussian_filter(image, kernel_size=3, sigma=1.0):
    """Gaussian weighted mean, independently per channel."""
    image = _as_float_image(image)
    kernel = gaussian_kernel(kernel_size, sigma)

    return _apply_kernel(image, kernel)


def median_filter(image, kernel_size=3):
    """Spatial median using our own window and middle-value selection."""
    size = _validate_size(kernel_size)
    image = _as_float_image(image)

    channels, padded = _padded_channels(image, size)
    height, width = image.shape[:2]
    result = np.empty(
        channels.shape, dtype=np.float64
    )
    middle = (size * size) // 2

    for channel in range(channels.shape[2]):
        windows = sliding_window_view(
            padded[..., channel], (size, size)
        )
        flattened = windows.reshape(
            height, width, size * size
        )
        result[..., channel] = np.partition(
            flattened, middle, axis=-1
        )[..., middle]

    return (
        result[..., 0] if image.ndim == 2
        else result
    )
