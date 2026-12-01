import numpy as np
import pytest

from src.method1_handcrafted.colour_features import (
    COLOUR_DIM,
    channel_moments,
    colour_feature_names,
    colour_features,
    normalized_histogram,
    rgb_hsv_channels,
)


def test_symmetric_moments_match_hand_calculation():
    np.testing.assert_allclose(
        channel_moments(
            np.array([[0.0, 1.0]])
        ),
        [0.5, 0.5, 0.0, 1.0],
    )


def test_asymmetric_moments_match_hand_calculation():
    np.testing.assert_allclose(
        channel_moments(
            np.array([[0.0, 0.0, 1.0]])
        ),
        [
            1 / 3,
            np.sqrt(2) / 3,
            1 / np.sqrt(2),
            1.5,
        ],
        atol=1e-12,
    )


@pytest.mark.parametrize(
    "value", [0.0, 0.3, 1.0]
)
def test_constant_channel_higher_moments_are_zero(value):
    actual = channel_moments(
        np.full((3, 4), value)
    )

    np.testing.assert_allclose(
        actual,
        [value, 0, 0, 0],
        atol=1e-15,
    )
    assert np.isfinite(actual).all()


def test_near_constant_channel_uses_documented_policy():
    actual = channel_moments(
        np.array([[0.3, 0.3 + 1e-13]])
    )

    assert actual[1] <= 1e-12
    np.testing.assert_array_equal(
        actual[2:], [0.0, 0.0]
    )


def test_histogram_edges_and_normalization():
    actual = normalized_histogram(
        np.array([[0, 0.25, 0.5, 0.75, 1]]),
        4,
    )

    np.testing.assert_allclose(
        actual, [0.2, 0.2, 0.2, 0.4]
    )
    np.testing.assert_allclose(
        actual.sum(), 1
    )


def test_histogram_values_around_a_boundary():
    values = np.array([[
        np.nextafter(0.25, 0.0),
        0.25,
        np.nextafter(0.25, 1.0),
        1.0,
    ]])

    np.testing.assert_allclose(
        normalized_histogram(values, 4),
        [0.25, 0.5, 0.0, 0.25],
    )


@pytest.mark.parametrize(
    "bins", [0, -1, 2.5, True]
)
def test_invalid_bin_counts_are_rejected(bins):
    with pytest.raises(ValueError):
        normalized_histogram(
            np.zeros((2, 2)), bins
        )


def test_primary_rgb_and_hsv_channel_conventions():
    image = np.array(
        [[[255, 0, 0], [0, 255, 0], [0, 0, 255]]],
        dtype=np.uint8,
    )

    rgb, hsv = rgb_hsv_channels(image)

    np.testing.assert_array_equal(
        rgb, image.astype(np.float64) / 255
    )
    np.testing.assert_allclose(
        hsv[0, :, 0],
        [0, 1 / 3, 2 / 3],
        atol=1e-6,
    )
    np.testing.assert_allclose(
        hsv[..., 1:], 1.0, atol=1e-6
    )


def test_primary_colour_vector_order_and_histograms():
    image = np.array(
        [[[255, 0, 0], [0, 255, 0], [0, 0, 255]]],
        dtype=np.uint8,
    )

    vector = colour_features(image)

    np.testing.assert_allclose(
        vector[:4],
        [1 / 3, np.sqrt(2) / 3, 1 / np.sqrt(2), 1.5],
        atol=1e-12,
    )
    np.testing.assert_allclose(
        vector[12:16],
        [1 / 3, np.sqrt(2 / 27), 0.0, 1.5],
        atol=1e-6,
    )

    expected_rgb = np.zeros(16)
    expected_rgb[0] = 2 / 3
    expected_rgb[-1] = 1 / 3

    for start in (24, 40, 56):
        np.testing.assert_allclose(
            vector[start:start + 16],
            expected_rgb,
        )

    expected_hue = np.zeros(18)
    expected_hue[[0, 6, 12]] = 1 / 3

    np.testing.assert_allclose(
        vector[72:90], expected_hue
    )


def test_achromatic_hue_policy():
    plane = np.array(
        [[0, 128, 255]], dtype=np.uint8
    )
    image = np.repeat(
        plane[..., None], 3, axis=2
    )

    _, hsv = rgb_hsv_channels(image)

    np.testing.assert_array_equal(
        hsv[..., :2], 0
    )

    vector = colour_features(image)

    np.testing.assert_array_equal(
        vector[12:20], 0
    )

    expected_hue = np.zeros(18)
    expected_hue[0] = 1

    np.testing.assert_array_equal(
        vector[72:90], expected_hue
    )


@pytest.mark.parametrize("value", [0, 255])
def test_single_pixel_descriptor_is_finite(value):
    vector = colour_features(
        np.full((1, 1, 3), value, dtype=np.uint8)
    )

    assert vector.shape == (90,)
    assert np.isfinite(vector).all()

    np.testing.assert_allclose(
        vector[0], value / 255
    )
    np.testing.assert_array_equal(
        vector[1:4], 0
    )


@pytest.mark.parametrize("size", [64, 96, 128])
def test_dimension_and_histogram_sums_at_required_resolutions(size):
    image = np.tile(
        np.array([10, 80, 240], dtype=np.uint8),
        (size, size, 1),
    )

    vector = colour_features(image)

    assert vector.shape == (COLOUR_DIM,) == (90,)
    assert vector.dtype == np.float64

    for start, end in (
        (24, 40), (40, 56), (56, 72), (72, 90)
    ):
        np.testing.assert_allclose(
            vector[start:end].sum(), 1.0
        )


def test_feature_names_are_unique_and_aligned():
    names = colour_feature_names()

    assert len(names) == len(set(names)) == 90
    assert names[:4] == [
        "colour.rgb.r.mean",
        "colour.rgb.r.std",
        "colour.rgb.r.skewness",
        "colour.rgb.r.kurtosis_raw",
    ]
    assert names[12] == "colour.hsv.h.mean"
    assert names[24] == "colour.rgb.r.hist_00"
    assert names[72] == "colour.hsv.h.hist_00"
    assert names[-1] == "colour.hsv.h.hist_17"


def test_pixel_permutation_preserves_global_descriptor():
    image = np.array(
        [
            [[20, 30, 40], [200, 10, 80]],
            [[60, 170, 90], [255, 250, 0]],
        ],
        dtype=np.uint8,
    )

    shuffled = image.reshape(
        -1, 3
    )[[3, 1, 0, 2]].reshape(image.shape)

    np.testing.assert_allclose(
        colour_features(image),
        colour_features(shuffled),
        atol=1e-12,
    )


def test_extraction_is_deterministic_and_keeps_input():
    image = np.arange(
        4 * 5 * 3, dtype=np.uint8
    ).reshape(4, 5, 3)
    original = image.copy()

    first = colour_features(image)

    np.testing.assert_array_equal(
        first, colour_features(image)
    )
    np.testing.assert_array_equal(
        image, original
    )


@pytest.mark.parametrize(
    "image",
    [
        np.zeros((2, 2)),
        np.zeros((2, 2, 4)),
        np.full((1, 1, 3), np.nan),
        np.full((1, 1, 3), -1),
        np.full((1, 1, 3), 256),
    ],
)
def test_invalid_rgb_inputs_are_rejected(image):
    with pytest.raises(ValueError):
        colour_features(image)


@pytest.mark.parametrize(
    "plane",
    [
        np.array([[-0.1]]),
        np.array([[1.1]]),
        np.array([[np.nan]]),
    ],
)
def test_invalid_unit_channels_are_rejected(plane):
    with pytest.raises(ValueError):
        channel_moments(plane)

    with pytest.raises(ValueError):
        normalized_histogram(plane, 4)
