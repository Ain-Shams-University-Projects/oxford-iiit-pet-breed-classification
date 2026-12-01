import cv2
import numpy as np


RGB_BINS = 16
HUE_BINS = 18
MOMENT_EPS = 1e-12
COLOUR_DIM = 24 + 3 * RGB_BINS + HUE_BINS

CHANNEL_NAMES = (
    "rgb.r", "rgb.g", "rgb.b",
    "hsv.h", "hsv.s", "hsv.v",
)
MOMENT_NAMES = (
    "mean", "std", "skewness", "kurtosis_raw"
)


def _unit_plane(channel):
    plane = np.asarray(channel)

    if (
        plane.ndim != 2
        or plane.size == 0
        or plane.dtype.kind not in "uif"
    ):
        raise ValueError(
            "Expected a nonempty numeric 2-D channel"
        )

    plane = plane.astype(
        np.float64, copy=False
    )

    if (
        not np.isfinite(plane).all()
        or np.any((plane < 0) | (plane > 1))
    ):
        raise ValueError(
            "Channel values must be finite and within [0, 1]"
        )

    return plane


def rgb_hsv_channels(image):
    """Input RGB: 0-255. Return RGB and HSV channels on scale 0-1."""
    array = np.asarray(image)

    if (
        array.ndim != 3
        or array.shape[2] != 3
        or min(array.shape[:2]) == 0
        or array.dtype.kind not in "uif"
    ):
        raise ValueError(
            "Expected a nonempty numeric RGB image"
        )

    rgb = array.astype(np.float64) / 255.0

    if (
        not np.isfinite(rgb).all()
        or np.any((rgb < 0) | (rgb > 1))
    ):
        raise ValueError(
            "RGB values must be finite and within [0, 255]"
        )

    hsv = cv2.cvtColor(
        rgb.astype(np.float32),
        cv2.COLOR_RGB2HSV,
    ).astype(np.float64)

    hsv[..., 0] = (
        np.mod(hsv[..., 0], 360.0) / 360.0
    )
    hsv[..., 1:] = np.clip(
        hsv[..., 1:], 0.0, 1.0
    )

    return rgb, hsv


def channel_moments(channel):
    """Population mean/std and standardized third/fourth moments."""
    plane = _unit_plane(channel)
    mean = float(plane.mean())
    centered = plane - mean
    std = float(
        np.sqrt(np.mean(centered * centered))
    )

    if std <= MOMENT_EPS:
        return np.array(
            [mean, std, 0.0, 0.0],
            dtype=np.float64,
        )

    z_score = centered / std

    return np.array(
        [
            mean,
            std,
            np.mean(z_score ** 3),
            np.mean(z_score ** 4),
        ],
        dtype=np.float64,
    )


def normalized_histogram(channel, bins):
    """Equal-width bins on [0,1]; last bin includes 1."""
    plane = _unit_plane(channel)

    if (
        isinstance(bins, (bool, np.bool_))
        or not isinstance(bins, (int, np.integer))
        or bins < 1
    ):
        raise ValueError(
            "bins must be a positive integer"
        )

    bins = int(bins)

    indices = np.minimum(
        np.floor(plane * bins).astype(np.int64),
        bins - 1,
    )

    counts = np.zeros(bins, dtype=np.int64)
    np.add.at(counts, indices.ravel(), 1)

    return (
        counts.astype(np.float64) / plane.size
    )


def colour_feature_names():
    names = [
        f"colour.{channel}.{moment}"
        for channel in CHANNEL_NAMES
        for moment in MOMENT_NAMES
    ]

    for channel in ("r", "g", "b"):
        names.extend(
            f"colour.rgb.{channel}.hist_{index:02d}"
            for index in range(RGB_BINS)
        )

    names.extend(
        f"colour.hsv.h.hist_{index:02d}"
        for index in range(HUE_BINS)
    )

    return names


def colour_features(image):
    """RGB/HSV moments, RGB histograms, then hue histogram."""
    rgb, hsv = rgb_hsv_channels(image)

    parts = [
        channel_moments(rgb[..., channel])
        for channel in range(3)
    ]

    parts.extend(
        channel_moments(hsv[..., channel])
        for channel in range(3)
    )

    parts.extend(
        normalized_histogram(
            rgb[..., channel], RGB_BINS
        )
        for channel in range(3)
    )

    parts.append(
        normalized_histogram(
            hsv[..., 0], HUE_BINS
        )
    )

    vector = np.concatenate(parts)

    if (
        vector.shape != (COLOUR_DIM,)
        or not np.isfinite(vector).all()
    ):
        raise ValueError(
            "Invalid colour feature vector"
        )

    return vector
