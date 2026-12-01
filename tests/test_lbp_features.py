import numpy as np
import pytest

from src.method1_handcrafted.grayscale import grayscale_image
from src.method1_handcrafted.lbp_features import (
    LBP_DIM,
    UNIFORM_LOOKUP,
    _bilinear_sample,
    lbp_feature_names,
    lbp_features,
    lbp_histograms,
    lbp_raw_codes,
    uniform_lbp_map,
)


def test_rgb_to_grayscale_has_correct_channel_order():
    image = np.array(
        [[[255, 0, 0], [0, 255, 0], [0, 0, 255]]],
        dtype=np.uint8,
    )

    result = grayscale_image(image)

    np.testing.assert_allclose(
        result,
        [[76.245, 149.685, 29.07]],
        atol=1e-12,
    )
    assert result.dtype == np.float64


def test_grayscale_input_is_copied():
    image = np.array([[10.0, 80.0]])
    result = grayscale_image(image)

    np.testing.assert_array_equal(result, image)
    assert not np.shares_memory(result, image)


@pytest.mark.parametrize(
    "image",
    [
        np.zeros((2, 2, 4)),
        np.full((2, 2), np.nan),
        np.empty((0, 2)),
        np.full((2, 2), -1),
        np.full((2, 2), 256),
    ],
)
def test_invalid_grayscale_inputs_are_rejected(image):
    with pytest.raises(ValueError):
        grayscale_image(image)


def test_bilinear_sample_matches_hand_calculation():
    image = np.array(
        [[0.0, 10.0], [20.0, 30.0]]
    )

    result = _bilinear_sample(
        image,
        np.array([0.25, 1.0]),
        np.array([0.75, 1.0]),
    )

    np.testing.assert_allclose(
        result, [12.5, 30.0]
    )


def test_uniform_lookup_known_patterns():
    expected = {
        0: 0,
        1: 1,
        3: 2,
        7: 3,
        15: 4,
        31: 5,
        63: 6,
        127: 7,
        255: 8,
        129: 2,
        85: 9,
    }

    for raw, label in expected.items():
        assert UNIFORM_LOOKUP[raw] == label


def test_uniform_lookup_class_counts_and_circular_rotation():
    counts = np.bincount(
        UNIFORM_LOOKUP, minlength=10
    )

    np.testing.assert_array_equal(
        counts,
        [1, 8, 8, 8, 8, 8, 8, 8, 1, 198],
    )

    for raw in range(256):
        rotated = (
            ((raw << 1) & 255) | (raw >> 7)
        )
        assert (
            UNIFORM_LOOKUP[raw]
            == UNIFORM_LOOKUP[rotated]
        )


@pytest.mark.parametrize(
    "value", [0.0, 37.25, 255.0]
)
def test_constant_image_uses_greater_or_equal_ties(value):
    image = np.full((8, 9), value)
    raw = lbp_raw_codes(image)

    assert raw.shape == (6, 7)
    assert raw.dtype == np.uint8

    np.testing.assert_array_equal(
        raw,
        np.full((6, 7), 255, dtype=np.uint8),
    )
    np.testing.assert_array_equal(
        uniform_lbp_map(image), 8
    )


def test_bright_center_and_dark_center():
    bright = np.zeros((3, 3))
    bright[1, 1] = 255

    np.testing.assert_array_equal(
        lbp_raw_codes(bright), [[0]]
    )
    np.testing.assert_array_equal(
        uniform_lbp_map(bright), [[0]]
    )

    dark = np.full((3, 3), 255.0)
    dark[1, 1] = 0

    np.testing.assert_array_equal(
        lbp_raw_codes(dark), [[255]]
    )
    np.testing.assert_array_equal(
        uniform_lbp_map(dark), [[8]]
    )


@pytest.mark.parametrize(
    "image,expected_raw",
    [
        (np.tile(np.arange(3), (3, 1)), 199),
        (
            np.tile(np.arange(3)[:, None], (1, 3)),
            241,
        ),
    ],
)
def test_ramp_codes_confirm_neighbour_order(image, expected_raw):
    np.testing.assert_array_equal(
        lbp_raw_codes(image), [[expected_raw]]
    )
    np.testing.assert_array_equal(
        uniform_lbp_map(image), [[5]]
    )


def test_nonuniform_pattern_has_miscellaneous_label():
    image = np.array(
        [[255, 0, 255], [0, 100, 0], [255, 0, 255]],
        dtype=float,
    )

    np.testing.assert_array_equal(
        lbp_raw_codes(image), [[170]]
    )
    np.testing.assert_array_equal(
        uniform_lbp_map(image), [[9]]
    )


def test_positive_affine_intensity_change_preserves_codes():
    image = np.arange(
        48, dtype=float
    ).reshape(6, 8)

    np.testing.assert_array_equal(
        lbp_raw_codes(image),
        lbp_raw_codes(2 * image + 10),
    )


def test_uniform_map_rotates_consistently_by_ninety_degrees():
    image = np.random.default_rng(480).integers(
        0, 256,
        size=(8, 10),
        dtype=np.uint8,
    )

    np.testing.assert_array_equal(
        uniform_lbp_map(np.rot90(image)),
        np.rot90(uniform_lbp_map(image)),
    )


def test_constant_map_histograms_are_individually_normalized():
    vector = lbp_histograms(
        np.full((8, 8), 8, dtype=np.uint8)
    )

    expected = np.zeros((17, 10))
    expected[:, 8] = 1

    np.testing.assert_array_equal(
        vector.reshape(17, 10), expected
    )
    np.testing.assert_allclose(
        vector.sum(), 17.0
    )


def test_spatial_histograms_have_row_major_order():
    codes = (
        np.arange(16).reshape(4, 4) % 10
    ).astype(np.uint8)

    vector = lbp_histograms(codes).reshape(17, 10)

    expected_global = np.array(
        [2, 2, 2, 2, 2, 2, 1, 1, 1, 1]
    ) / 16

    np.testing.assert_allclose(
        vector[0], expected_global
    )
    np.testing.assert_array_equal(
        vector[1:],
        np.eye(10)[codes.ravel()],
    )


def test_uneven_cells_cover_the_full_valid_map():
    codes = np.zeros(
        (5, 7), dtype=np.uint8
    )
    rows = [0, 1, 2, 3, 5]
    cols = [0, 1, 3, 5, 7]

    for row in range(4):
        for col in range(4):
            codes[
                rows[row]:rows[row + 1],
                cols[col]:cols[col + 1],
            ] = (4 * row + col) % 10

    vector = lbp_histograms(codes).reshape(17, 10)

    np.testing.assert_allclose(
        vector[0],
        np.array(
            [3, 4, 4, 6, 5, 6, 2, 2, 1, 2]
        ) / 35,
    )
    np.testing.assert_array_equal(
        vector[1:],
        np.eye(10)[np.arange(16) % 10],
    )


@pytest.mark.parametrize(
    "size", [64, 96, 128]
)
def test_descriptor_contract_at_required_resolutions(size):
    image = np.tile(
        np.array([10, 80, 240], dtype=np.uint8),
        (size, size, 1),
    )
    original = image.copy()

    assert uniform_lbp_map(image).shape == (
        size - 2, size - 2
    )

    vector = lbp_features(image)

    assert vector.shape == (LBP_DIM,) == (170,)
    assert vector.dtype == np.float64
    assert np.isfinite(vector).all()

    np.testing.assert_allclose(
        vector.reshape(17, 10).sum(axis=1), 1
    )
    np.testing.assert_array_equal(
        vector, lbp_features(image)
    )
    np.testing.assert_array_equal(
        image, original
    )


def test_feature_names_match_descriptor_order():
    names = lbp_feature_names()

    assert len(names) == len(set(names)) == 170
    assert names[0] == "lbp.global.bin_00"
    assert names[10] == "lbp.grid.r0.c0.bin_00"
    assert names[20] == "lbp.grid.r0.c1.bin_00"
    assert names[50] == "lbp.grid.r1.c0.bin_00"
    assert names[-1] == "lbp.grid.r3.c3.bin_09"


@pytest.mark.parametrize(
    "codes",
    [
        np.zeros((3, 4), dtype=np.uint8),
        np.zeros((4, 4), dtype=float),
        np.full((4, 4), -1),
        np.full((4, 4), 10),
    ],
)
def test_invalid_uniform_maps_are_rejected(codes):
    with pytest.raises(ValueError):
        lbp_histograms(codes)


def test_small_images_are_rejected_at_the_appropriate_stage():
    with pytest.raises(ValueError, match="at least 3"):
        lbp_raw_codes(np.zeros((2, 3)))

    with pytest.raises(ValueError, match="at least 4"):
        lbp_features(np.zeros((5, 5)))
