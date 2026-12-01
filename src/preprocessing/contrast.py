import cv2
import numpy as np


def _as_plane(channel):
    plane = np.asarray(channel)

    if (
        plane.ndim != 2
        or plane.size == 0
        or plane.dtype.kind not in "uif"
    ):
        raise ValueError(
            "Expected a nonempty numeric 2-D intensity plane"
        )

    plane = plane.astype(np.float64, copy=False)

    if (
        not np.all(np.isfinite(plane))
        or np.any((plane < 0) | (plane > 255))
    ):
        raise ValueError(
            "Intensity values must be finite and within [0, 255]"
        )

    return plane


def _quantize256(plane):
    """Round half up to levels 0-255; input must already be validated."""
    return np.floor(plane + 0.5).astype(np.uint8)


def histogram256(channel):
    """Count pixels using our own indexed accumulation."""
    plane = _as_plane(channel)
    levels = _quantize256(plane)

    counts = np.zeros(256, dtype=np.int64)
    np.add.at(counts, levels.ravel(), 1)

    return counts


def equalize_histogram(channel):
    """CDF-min equalization; preserve single-bin inputs."""
    plane = _as_plane(channel)
    counts = histogram256(plane)
    occupied = np.flatnonzero(counts)

    if occupied.size == 1:
        return plane.copy()

    cdf = np.cumsum(counts, dtype=np.int64)
    cdf_min = int(cdf[occupied[0]])

    lookup = (
        255.0
        * (cdf.astype(np.float64) - cdf_min)
        / (plane.size - cdf_min)
    )
    lookup = np.clip(lookup, 0.0, 255.0)

    return lookup[_quantize256(plane)]


def contrast_stretch(channel):
    """Map this plane's observed minimum/maximum to 0/255."""
    plane = _as_plane(channel)
    low = float(plane.min())
    high = float(plane.max())

    if high == low:
        return plane.copy()

    result = 255.0 * ((plane - low) / (high - low))

    return np.clip(result, 0.0, 255.0)

def normalize_intensity(channel):
    """Per-image population z-score, then fixed +/-3 sigma mapping."""
    plane = _as_plane(channel)
    centered = plane - float(plane.mean())
    std = float(
        np.sqrt(np.mean(centered * centered))
    )

    # Preserve constant and numerically near-constant planes.
    if std <= 1e-8:
        return plane.copy()

    z_score = centered / std

    return np.clip(
        127.5 + 42.5 * z_score,
        0.0,
        255.0,
    )

def contrast_rgb(image, method):
    """Adjust HSV value; return fresh float64 RGB on scale 0-255."""
    if method not in {
        "none", "equalize", "stretch", "normalize"
    }:
        raise ValueError(
            "method must be 'none', 'equalize', "
            "'stretch', or 'normalize'"
        )

    array = np.asarray(image)

    if array.ndim != 3 or array.shape[2] != 3:
        raise ValueError(
            "Expected an RGB image with shape (H, W, 3)"
        )

    rgb = np.stack(
        [
            _as_plane(array[..., channel])
            for channel in range(3)
        ],
        axis=-1,
    )

    if method == "none":
        return rgb

    hsv = cv2.cvtColor(
        (rgb / 255.0).astype(np.float32),
        cv2.COLOR_RGB2HSV,
    )
    value = hsv[..., 2].astype(np.float64) * 255.0

    operations = {
        "equalize": equalize_histogram,
        "stretch": contrast_stretch,
        "normalize": normalize_intensity,
    }

    hsv[..., 2] = (
        operations[method](value) / 255.0
    ).astype(np.float32)

    result = cv2.cvtColor(
        hsv, cv2.COLOR_HSV2RGB
    )

    return np.clip(
        result.astype(np.float64) * 255.0,
        0.0,
        255.0,
    )
