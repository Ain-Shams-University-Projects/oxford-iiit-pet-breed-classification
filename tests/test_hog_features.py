import numpy as np
import pytest

from src.method1_handcrafted.hog_features import (
    assemble_hog_blocks,
    hog_blocks,
    hog_features,
    l2_hys,
    pool_hog_blocks,
    pooled_hog_features,
)


@pytest.mark.parametrize(
    "size, block_shape, full_dimension",
    [
        (64, (7, 7, 36), 1764),
        (96, (11, 11, 36), 4356),
        (128, (15, 15, 36), 8100),
    ],
)
def test_dimensions(
    size, block_shape, full_dimension
):
    image = np.random.default_rng(480).uniform(
        0.0,
        255.0,
        size=(size, size, 3),
    )

    blocks = hog_blocks(image)
    full = hog_features(image)
    pooled = pooled_hog_features(image)

    assert blocks.shape == block_shape
    assert full.shape == (full_dimension,)
    assert pooled.shape == (576,)

    assert full.dtype == np.float64
    assert pooled.dtype == np.float64

    assert np.isfinite(full).all()
    assert np.isfinite(pooled).all()

    np.testing.assert_array_equal(
        full,
        blocks.ravel(),
    )


def test_block_assembly_order_and_overlap():
    cells = np.arange(
        3 * 4 * 9,
        dtype=np.float64,
    ).reshape(3, 4, 9)

    blocks = assemble_hog_blocks(cells)

    assert blocks.shape == (2, 3, 36)

    # First block contains cells:
    # (0,0), (0,1), (1,0), (1,1).
    expected_first = np.concatenate(
        [
            cells[0, 0],
            cells[0, 1],
            cells[1, 0],
            cells[1, 1],
        ]
    )

    np.testing.assert_array_equal(
        blocks[0, 0],
        expected_first,
    )

    # Moving right advances one cell, so the blocks overlap.
    expected_next = np.concatenate(
        [
            cells[0, 1],
            cells[0, 2],
            cells[1, 1],
            cells[1, 2],
        ]
    )

    np.testing.assert_array_equal(
        blocks[0, 1],
        expected_next,
    )

    # Check movement along the block-row axis too.
    np.testing.assert_array_equal(
        blocks[1, 0],
        cells[1:3, 0:2].ravel(),
    )


def test_l2_hys_matches_hand_calculation():
    vector = np.array([3.0, 4.0, 0.0])

    # First norm is sqrt(3^2 + 4^2 + epsilon^2).
    first = vector / np.sqrt(
        25.0 + 1e-10
    )

    clipped = np.minimum(first, 0.2)

    expected = clipped / np.sqrt(
        np.sum(clipped ** 2) + 1e-10
    )

    np.testing.assert_allclose(
        l2_hys(vector),
        expected,
        rtol=1e-14,
    )


def test_normalization_is_independent_per_block():
    blocks = np.array(
        [
            [3.0, 4.0, 0.0],
            [0.0, 0.0, 5.0],
        ]
    )

    combined = l2_hys(blocks)

    for index in range(len(blocks)):
        np.testing.assert_array_equal(
            combined[index],
            l2_hys(blocks[index]),
        )


@pytest.mark.parametrize(
    "level",
    [0.0, 127.0, 255.0],
)
def test_constant_images_produce_zero_descriptors(
    level
):
    image = np.full(
        (64, 64, 3),
        level,
    )

    assert np.all(hog_features(image) == 0)
    assert np.all(
        pooled_hog_features(image) == 0
    )


@pytest.mark.parametrize(
    "grid_size",
    [7, 11, 15],
)
def test_pooling_regions_and_coordinate_order(
    grid_size
):
    blocks = np.arange(
        grid_size * grid_size * 36,
        dtype=np.float64,
    ).reshape(grid_size, grid_size, 36)

    pooled = pool_hog_blocks(
        blocks
    ).reshape(4, 4, 36)

    # Independently calculate the region boundaries.
    sizes = [
        grid_size // 4
        + int(index < grid_size % 4)
        for index in range(4)
    ]

    edges = np.concatenate(
        ([0], np.cumsum(sizes))
    )

    for row in range(4):
        for column in range(4):
            region = blocks[
                edges[row]:edges[row + 1],
                edges[column]:edges[column + 1],
            ]

            expected = (
                region.sum(axis=(0, 1))
                / (sizes[row] * sizes[column])
            )

            np.testing.assert_allclose(
                pooled[row, column],
                expected,
            )


def test_contrast_reversal_preserves_unsigned_hog():
    image = np.random.default_rng(480).uniform(
        30.0,
        180.0,
        size=(64, 64),
    )

    reversed_image = 255.0 - image

    np.testing.assert_allclose(
        hog_features(image),
        hog_features(reversed_image),
        atol=1e-12,
        rtol=1e-12,
    )


def test_input_is_preserved_and_results_repeat():
    image = np.random.default_rng(480).integers(
        0,
        256,
        size=(64, 64, 3),
        dtype=np.uint8,
    )

    before = image.copy()

    first_full = hog_features(image)
    first_pooled = pooled_hog_features(image)

    np.testing.assert_array_equal(
        image,
        before,
    )

    np.testing.assert_array_equal(
        first_full,
        hog_features(image),
    )

    np.testing.assert_array_equal(
        first_pooled,
        pooled_hog_features(image),
    )


@pytest.mark.parametrize(
    "bad_cells",
    [
        np.zeros((1, 2, 9)),
        np.zeros((2, 2, 8)),
        np.full((2, 2, 9), np.nan),
        np.full((2, 2, 9), -1.0),
    ],
)
def test_invalid_cell_grids_are_rejected(
    bad_cells
):
    with pytest.raises(ValueError):
        assemble_hog_blocks(bad_cells)


@pytest.mark.parametrize(
    "bad_blocks",
    [
        np.zeros((3, 4, 36)),
        np.zeros((4, 4, 35)),
        np.full((4, 4, 36), np.inf),
        np.full((4, 4, 36), -1.0),
    ],
)
def test_invalid_pooling_inputs_are_rejected(
    bad_blocks
):
    with pytest.raises(ValueError):
        pool_hog_blocks(bad_blocks)
