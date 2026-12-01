import numpy as np

from src.method1_handcrafted.hog_cells import (
    ORIENTATION_BINS,
    hog_cell_histograms,
)


BLOCK_SIZE = 2
BLOCK_DIM = BLOCK_SIZE * BLOCK_SIZE * ORIENTATION_BINS

NORMALIZATION_EPS = 1e-5
HYS_CLIP = 0.2

POOL_GRID = 4
POOLED_HOG_DIM = POOL_GRID * POOL_GRID * BLOCK_DIM


def _nonnegative_array(values):
    """Validate and copy finite nonnegative numeric values."""
    array = np.asarray(values)

    if array.dtype.kind not in "uif":
        raise ValueError(
            "Expected a numeric array"
        )

    array = array.astype(np.float64)

    if (
        not np.isfinite(array).all()
        or np.any(array < 0)
    ):
        raise ValueError(
            "Values must be finite and nonnegative"
        )

    return array


def l2_hys(values):
    """Normalize independently along the last array axis.

    Steps:
        L2 normalization, clipping, L2 normalization again.

    Zero vectors remain zero.
    """
    array = _nonnegative_array(values)

    if array.ndim == 0 or array.shape[-1] == 0:
        raise ValueError(
            "Expected a nonempty final vector axis"
        )

    denominator = np.sqrt(
        np.sum(
            array * array,
            axis=-1,
            keepdims=True,
        )
        + NORMALIZATION_EPS ** 2
    )

    normalized = array / denominator

    clipped = np.minimum(
        normalized,
        HYS_CLIP,
    )

    denominator = np.sqrt(
        np.sum(
            clipped * clipped,
            axis=-1,
            keepdims=True,
        )
        + NORMALIZATION_EPS ** 2
    )

    return clipped / denominator


def assemble_hog_blocks(cell_histograms):
    """Collect overlapping 2x2-cell blocks without normalization.

    Input:
        (cell_rows, cell_columns, 9)

    Output:
        (cell_rows - 1, cell_columns - 1, 36)

    Within each block, order is:
        cell row, cell column, orientation bin.

    Block stride is one cell along each axis.
    """
    cells = _nonnegative_array(
        cell_histograms
    )

    if (
        cells.ndim != 3
        or cells.shape[2] != ORIENTATION_BINS
        or min(cells.shape[:2]) < BLOCK_SIZE
    ):
        raise ValueError(
            "Expected a cell grid of at least "
            "2x2 cells with 9 bins per cell"
        )

    block_rows = cells.shape[0] - 1
    block_columns = cells.shape[1] - 1

    blocks = np.empty(
        (block_rows, block_columns, BLOCK_DIM),
        dtype=np.float64,
    )

    for row in range(block_rows):
        for column in range(block_columns):
            block = cells[
                row:row + BLOCK_SIZE,
                column:column + BLOCK_SIZE,
                :,
            ]

            blocks[row, column] = block.ravel()

    return blocks


def hog_blocks(image):
    """Return the spatial grid of L2-Hys-normalized HOG blocks."""
    cells = hog_cell_histograms(image)

    blocks = assemble_hog_blocks(cells)

    return l2_hys(blocks)


def hog_features(image):
    """Return full HOG as a one-dimensional float64 vector.

    Order:
        block row, block column,
        cell row, cell column, orientation bin.

    Expects an already preprocessed image.
    """
    return hog_blocks(image).ravel()


def pool_hog_blocks(blocks):
    """Average normalized blocks within a 4x4 spatial grid.

    Each of the 16 regions contributes 36 values.

    Unequal block-grid dimensions are partitioned using
    np.array_split: earlier regions receive any extra blocks.

    No additional normalization follows averaging.
    """
    array = _nonnegative_array(blocks)

    if (
        array.ndim != 3
        or array.shape[2] != BLOCK_DIM
        or min(array.shape[:2]) < POOL_GRID
    ):
        raise ValueError(
            "Expected a block grid of at least "
            "4x4 blocks with 36 values per block"
        )

    row_groups = np.array_split(
        np.arange(array.shape[0]),
        POOL_GRID,
    )

    column_groups = np.array_split(
        np.arange(array.shape[1]),
        POOL_GRID,
    )

    parts = []

    for rows in row_groups:
        for columns in column_groups:
            region = array[
                np.ix_(rows, columns)
            ]

            parts.append(
                region.mean(axis=(0, 1))
            )

    return np.concatenate(parts)


def pooled_hog_features(image):
    """Return the 576-value spatially pooled HOG descriptor.

    Expects an already preprocessed image.
    """
    return pool_hog_blocks(
        hog_blocks(image)
    )
