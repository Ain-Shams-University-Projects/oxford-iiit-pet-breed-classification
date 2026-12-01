import numpy as np

from src.method1_handcrafted.grayscale import grayscale_image


GLCM_LEVELS = 16
GLCM_OFFSETS = (
    (0, 1), (-1, 1), (-1, 0), (-1, -1),
    (0, 2), (-2, 2), (-2, 0), (-2, -2),
)
STAT_NAMES = (
    "contrast",
    "homogeneity",
    "energy",
    "correlation",
    "entropy",
)
GLCM_DIM = len(GLCM_OFFSETS) * len(STAT_NAMES)
CORRELATION_EPS = 1e-12


def _validate_levels(levels):
    if (
        isinstance(levels, (bool, np.bool_))
        or not isinstance(levels, (int, np.integer))
        or not 2 <= levels <= 256
    ):
        raise ValueError(
            "levels must be an integer from 2 to 256"
        )

    return int(levels)


def quantize_grayscale(image, levels=GLCM_LEVELS):
    """Round grayscale half up, then group into equal-width levels."""
    levels = _validate_levels(levels)
    gray = grayscale_image(image)
    gray8 = np.floor(gray + 0.5).astype(np.uint32)

    return (
        (gray8 * levels) // 256
    ).astype(np.uint8)


def glcm_matrix(
    quantized,
    offset,
    levels=GLCM_LEVELS,
    symmetric=True,
):
    """Normalized co-occurrences; exclude out-of-image pairs."""
    levels = _validate_levels(levels)
    codes = np.asarray(quantized)

    if (
        codes.ndim != 2
        or codes.size == 0
        or codes.dtype.kind not in "ui"
        or np.any((codes < 0) | (codes >= levels))
    ):
        raise ValueError(
            "Expected a nonempty 2-D integer image "
            "with valid quantized levels"
        )

    if (
        not isinstance(offset, (tuple, list))
        or len(offset) != 2
        or any(
            isinstance(value, (bool, np.bool_))
            or not isinstance(value, (int, np.integer))
            for value in offset
        )
    ):
        raise ValueError(
            "offset must contain two integer displacements"
        )

    dr, dc = map(int, offset)

    if dr == 0 and dc == 0:
        raise ValueError("offset must be nonzero")

    if type(symmetric) is not bool:
        raise ValueError(
            "symmetric must be a boolean"
        )

    height, width = codes.shape

    r0 = max(0, -dr)
    r1 = min(height, height - dr)
    c0 = max(0, -dc)
    c1 = min(width, width - dc)

    if r0 >= r1 or c0 >= c1:
        raise ValueError(
            "offset has no valid pixel pairs"
        )

    first = codes[r0:r1, c0:c1]
    second = codes[
        r0 + dr:r1 + dr,
        c0 + dc:c1 + dc,
    ]

    counts = np.zeros(
        (levels, levels),
        dtype=np.int64,
    )
    np.add.at(
        counts,
        (first.ravel(), second.ravel()),
        1,
    )

    if symmetric:
        counts = counts + counts.T

    return (
        counts.astype(np.float64) / counts.sum()
    )


def glcm_statistics(matrix):
    """Contrast, homogeneity, sqrt(ASM), correlation, base-2 entropy."""
    matrix = np.asarray(matrix)

    if (
        matrix.ndim != 2
        or matrix.shape[0] != matrix.shape[1]
        or matrix.size == 0
        or matrix.dtype.kind not in "uif"
    ):
        raise ValueError(
            "Expected a nonempty square probability matrix"
        )

    p = matrix.astype(np.float64, copy=False)

    if (
        not np.isfinite(p).all()
        or np.any(p < 0)
    ):
        raise ValueError(
            "Probabilities must be finite and nonnegative"
        )

    total = float(p.sum())

    if not np.isclose(
        total, 1.0, rtol=0, atol=1e-12
    ):
        raise ValueError(
            "GLCM probabilities must sum to one"
        )

    p = p / total

    i, j = np.indices(
        p.shape, dtype=np.float64
    )
    difference = i - j

    contrast = float(
        np.sum(p * difference ** 2)
    )
    homogeneity = float(
        np.sum(p / (1.0 + difference ** 2))
    )
    energy = float(
        np.sqrt(np.sum(p * p))
    )

    levels = np.arange(
        p.shape[0], dtype=np.float64
    )
    row_prob = p.sum(axis=1)
    col_prob = p.sum(axis=0)

    mean_i = float(levels @ row_prob)
    mean_j = float(levels @ col_prob)

    std_i = float(
        np.sqrt(
            ((levels - mean_i) ** 2) @ row_prob
        )
    )
    std_j = float(
        np.sqrt(
            ((levels - mean_j) ** 2) @ col_prob
        )
    )

    if (
        std_i <= CORRELATION_EPS
        or std_j <= CORRELATION_EPS
    ):
        correlation = 1.0
    else:
        correlation = float(
            np.sum(
                p * (i - mean_i) * (j - mean_j)
            )
            / (std_i * std_j)
        )
        correlation = float(
            np.clip(correlation, -1.0, 1.0)
        )

    positive = p[p > 0]
    entropy = max(
        0.0,
        float(
            -np.sum(
                positive * np.log2(positive)
            )
        ),
    )

    return np.array(
        [
            contrast,
            homogeneity,
            energy,
            correlation,
            entropy,
        ],
        dtype=np.float64,
    )


def glcm_feature_names():
    return [
        f"glcm.dr{dr}.dc{dc}.{statistic}"
        for dr, dc in GLCM_OFFSETS
        for statistic in STAT_NAMES
    ]


def glcm_features(image):
    """Five statistics per offset; one 40-value vector."""
    quantized = quantize_grayscale(image)

    if min(quantized.shape) < 3:
        raise ValueError(
            "GLCM descriptor needs an image at least 3 x 3"
        )

    vector = np.concatenate([
        glcm_statistics(
            glcm_matrix(quantized, offset)
        )
        for offset in GLCM_OFFSETS
    ])

    if (
        vector.shape != (GLCM_DIM,)
        or not np.isfinite(vector).all()
    ):
        raise ValueError(
            "Invalid GLCM feature vector"
        )

    return vector
