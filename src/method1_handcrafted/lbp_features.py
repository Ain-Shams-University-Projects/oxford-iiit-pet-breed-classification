import numpy as np

from src.method1_handcrafted.grayscale import grayscale_image


LBP_NEIGHBOURS = 8
LBP_RADIUS = 1.0
LBP_BINS = 10
GRID_ROWS = 4
GRID_COLS = 4
LBP_DIM = LBP_BINS * (1 + GRID_ROWS * GRID_COLS)
TIE_EPS = 1e-10


def _uniform_lookup():
    raw = np.arange(256, dtype=np.uint16)
    shifts = np.arange(8, dtype=np.uint16)
    bits = (raw[:, None] >> shifts) & 1

    transitions = np.sum(
        bits != np.roll(bits, -1, axis=1),
        axis=1,
    )
    ones = bits.sum(axis=1)

    table = np.where(
        transitions <= 2, ones, 9
    ).astype(np.uint8)

    table.setflags(write=False)
    return table


UNIFORM_LOOKUP = _uniform_lookup()


def _bilinear_sample(image, rows, cols):
    row0 = np.floor(rows).astype(np.intp)
    col0 = np.floor(cols).astype(np.intp)

    row1 = np.minimum(
        row0 + 1, image.shape[0] - 1
    )
    col1 = np.minimum(
        col0 + 1, image.shape[1] - 1
    )

    wy = rows - row0
    wx = cols - col0

    top = (
        image[row0, col0]
        + wx * (
            image[row0, col1] - image[row0, col0]
        )
    )
    bottom = (
        image[row1, col0]
        + wx * (
            image[row1, col1] - image[row1, col0]
        )
    )

    return top + wy * (bottom - top)


def lbp_raw_codes(image):
    """Circular LBP: east first, then counterclockwise; valid centres only."""
    gray = grayscale_image(image)
    height, width = gray.shape

    if height < 3 or width < 3:
        raise ValueError(
            "Circular LBP needs an image at least 3 x 3"
        )

    rows, cols = np.meshgrid(
        np.arange(1, height - 1),
        np.arange(1, width - 1),
        indexing="ij",
    )
    center = gray[1:-1, 1:-1]

    diagonal = np.sqrt(0.5)
    offsets = (
        (0.0, 1.0),
        (-diagonal, diagonal),
        (-1.0, 0.0),
        (-diagonal, -diagonal),
        (0.0, -1.0),
        (diagonal, -diagonal),
        (1.0, 0.0),
        (diagonal, diagonal),
    )

    codes = np.zeros(
        center.shape, dtype=np.uint8
    )

    for bit, (dy, dx) in enumerate(offsets):
        neighbour = _bilinear_sample(
            gray, rows + dy, cols + dx
        )
        selected = (
            neighbour >= center - TIE_EPS
        ).astype(np.uint8)

        codes |= selected << bit

    return codes


def uniform_lbp_map(image):
    """riu2 labels: 0-8 uniform; 9 nonuniform."""
    return UNIFORM_LOOKUP[
        lbp_raw_codes(image)
    ]


def _histogram(codes):
    counts = np.zeros(
        LBP_BINS, dtype=np.int64
    )
    np.add.at(counts, codes.ravel(), 1)

    return (
        counts.astype(np.float64) / codes.size
    )


def lbp_histograms(code_map):
    """Global histogram, then 4x4 cells in row-major order."""
    codes = np.asarray(code_map)

    if (
        codes.ndim != 2
        or min(codes.shape) < 4
        or codes.dtype.kind not in "ui"
        or np.any(
            (codes < 0) | (codes >= LBP_BINS)
        )
    ):
        raise ValueError(
            "Expected an integer LBP map at least "
            "4 x 4 with labels 0-9"
        )

    row_edges = np.linspace(
        0, codes.shape[0],
        GRID_ROWS + 1,
        dtype=int,
    )
    col_edges = np.linspace(
        0, codes.shape[1],
        GRID_COLS + 1,
        dtype=int,
    )

    parts = [_histogram(codes)]

    for row in range(GRID_ROWS):
        for col in range(GRID_COLS):
            cell = codes[
                row_edges[row]:row_edges[row + 1],
                col_edges[col]:col_edges[col + 1],
            ]
            parts.append(_histogram(cell))

    return np.concatenate(parts)


def lbp_feature_names():
    names = [
        f"lbp.global.bin_{label:02d}"
        for label in range(LBP_BINS)
    ]

    for row in range(GRID_ROWS):
        for col in range(GRID_COLS):
            names.extend(
                f"lbp.grid.r{row}.c{col}.bin_{label:02d}"
                for label in range(LBP_BINS)
            )

    return names


def lbp_features(image):
    """Global and spatial LBP histograms: one 170-value vector."""
    return lbp_histograms(
        uniform_lbp_map(image)
    )
