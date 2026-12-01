import numpy as np
import pytest

from src.method1_handcrafted.hog_cells import (
    image_gradients,
    gradient_magnitude_orientation,
    hog_cell_histograms,
)


@pytest.mark.parametrize(
    "size, expected_shape",
    [
        (64, (8, 8, 9)),
        (96, (12, 12, 9)),
        (128, (16, 16, 9)),
    ],
)
def test_cell_histogram_dimensions(
    size, expected_shape
):
    image = np.zeros(
        (size, size, 3),
        dtype=np.uint8,
    )

    histograms = hog_cell_histograms(image)

    assert histograms.shape == expected_shape
    assert histograms.dtype == np.float64


def test_constant_image_has_zero_gradients():
    image = np.full(
        (16, 16),
        100.0,
    )

    magnitude, orientation = (
        gradient_magnitude_orientation(image)
    )

    assert np.all(magnitude == 0)
    assert np.isfinite(orientation).all()
    assert np.all(hog_cell_histograms(image) == 0)


def test_horizontal_ramp():
    image = np.tile(
        np.arange(16, dtype=np.float64),
        (16, 1),
    )

    gx, gy = image_gradients(image)

    # Interior horizontal difference: (x+1) - (x-1).
    np.testing.assert_array_equal(
        gx[:, 1:-1],
        np.full((16, 14), 2.0),
    )

    # Reflection makes the normal derivative zero
    # at the left and right outside edges.
    np.testing.assert_array_equal(
        gx[:, [0, -1]],
        np.zeros((16, 2)),
    )

    assert np.all(gy == 0)

    histograms = hog_cell_histograms(image)

    # Each 8x8 cell has seven active columns:
    # 7 columns * 8 rows * magnitude 2 = 112.
    np.testing.assert_allclose(
        histograms[..., 0],
        np.full((2, 2), 112.0),
    )

    assert np.all(histograms[..., 1:] == 0)


def test_vertical_ramp_splits_between_bins():
    image = np.tile(
        np.arange(16, dtype=np.float64)[:, None],
        (1, 16),
    )

    histograms = hog_cell_histograms(image)

    # Vertical gradients have orientation 90 degrees.
    # This lies halfway between centers 80 and 100.
    np.testing.assert_allclose(
        histograms[..., 4],
        np.full((2, 2), 56.0),
    )

    np.testing.assert_allclose(
        histograms[..., 5],
        np.full((2, 2), 56.0),
    )

    np.testing.assert_allclose(
        histograms.sum(),
        448.0,
    )


def test_circular_orientation_interpolation():
    y, x = np.indices((32, 32))

    # Interior gradient direction is -10 degrees,
    # which becomes unsigned orientation 170 degrees.
    image = (
        80.0
        + x
        - np.tan(np.deg2rad(10.0)) * y
    )

    histograms = hog_cell_histograms(image)

    # This interior cell has no image-border pixels.
    cell = histograms[1, 1]

    assert cell[0] > 0
    assert cell[8] > 0

    np.testing.assert_allclose(
        cell[0],
        cell[8],
        rtol=1e-12,
    )

    np.testing.assert_allclose(
        cell[1:8],
        0.0,
        atol=1e-12,
    )


def test_orientation_voting_preserves_magnitude():
    image = np.random.default_rng(480).uniform(
        0.0,
        255.0,
        size=(32, 32),
    )

    magnitude, _ = (
        gradient_magnitude_orientation(image)
    )

    histograms = hog_cell_histograms(image)

    # Splitting a vote must neither create nor lose mass.
    np.testing.assert_allclose(
        histograms.sum(),
        magnitude.sum(),
    )


def test_input_is_not_modified():
    image = np.random.default_rng(480).integers(
        0,
        256,
        size=(32, 32, 3),
        dtype=np.uint8,
    )

    before = image.copy()

    hog_cell_histograms(image)

    np.testing.assert_array_equal(
        image,
        before,
    )


@pytest.mark.parametrize(
    "image",
    [
        np.zeros((15, 16)),
        np.zeros((16, 17)),
        np.full((16, 16), np.nan),
        np.full((16, 16), -1.0),
    ],
)
def test_invalid_images_are_rejected(image):
    with pytest.raises(ValueError):
        hog_cell_histograms(image)
