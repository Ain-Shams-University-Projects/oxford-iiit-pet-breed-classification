import numpy as np
import pytest

from src.method1_handcrafted.glcm_features import (
    GLCM_DIM,
    GLCM_OFFSETS,
    glcm_feature_names,
    glcm_features,
    glcm_matrix,
    glcm_statistics,
    quantize_grayscale,
)


def test_quantization_rounding_and_bin_boundaries():
    image = np.array([[
        0, 15.49, 15.5, 16, 31.49,
        31.5, 239.49, 239.5, 255,
    ]])

    result = quantize_grayscale(image)

    np.testing.assert_array_equal(
        result,
        [[0, 0, 1, 1, 1, 2, 14, 15, 15]],
    )
    assert result.dtype == np.uint8


@pytest.mark.parametrize(
    "value,expected",
    [(0, 0), (16, 1), (255, 15)],
)
def test_rgb_neutral_levels_are_quantized_consistently(
    value, expected
):
    image = np.full(
        (2, 3, 3), value, dtype=np.uint8
    )

    np.testing.assert_array_equal(
        quantize_grayscale(image), expected
    )


@pytest.mark.parametrize(
    "levels", [1, 257, 2.5, True]
)
def test_invalid_level_counts_are_rejected(levels):
    with pytest.raises(ValueError):
        quantize_grayscale(
            np.zeros((2, 2)), levels
        )


def test_directed_matrix_matches_known_pair_counts():
    codes = np.array(
        [
            [0, 0, 1, 1],
            [0, 0, 1, 1],
            [0, 2, 2, 2],
            [2, 2, 3, 3],
        ],
        dtype=np.uint8,
    )
    counts = np.array([
        [2, 2, 1, 0],
        [0, 2, 0, 0],
        [0, 0, 3, 1],
        [0, 0, 0, 1],
    ])

    np.testing.assert_allclose(
        glcm_matrix(
            codes, (0, 1),
            levels=4, symmetric=False,
        ),
        counts / 12,
    )
    np.testing.assert_allclose(
        glcm_matrix(
            codes, (0, 1), levels=4
        ),
        (counts + counts.T) / 24,
    )


@pytest.mark.parametrize(
    "offset", GLCM_OFFSETS
)
def test_signed_offsets_match_small_scalar_reference(offset):
    codes = np.array(
        [
            [0, 1, 2, 3],
            [2, 0, 3, 1],
            [3, 2, 1, 0],
        ],
        dtype=np.uint8,
    )
    expected = np.zeros(
        (4, 4), dtype=np.int64
    )
    dr, dc = offset

    for row in range(codes.shape[0]):
        for col in range(codes.shape[1]):
            other_row = row + dr
            other_col = col + dc

            if (
                0 <= other_row < codes.shape[0]
                and 0 <= other_col < codes.shape[1]
            ):
                expected[
                    codes[row, col],
                    codes[other_row, other_col],
                ] += 1

    np.testing.assert_allclose(
        glcm_matrix(
            codes, offset,
            levels=4, symmetric=False,
        ),
        expected / expected.sum(),
    )


def test_reverse_offset_transposes_directed_matrix():
    codes = np.array(
        [[0, 1, 2], [2, 0, 1], [1, 2, 0]],
        dtype=np.uint8,
    )

    forward = glcm_matrix(
        codes, (-1, 1),
        levels=3, symmetric=False,
    )
    reverse = glcm_matrix(
        codes, (1, -1),
        levels=3, symmetric=False,
    )

    np.testing.assert_array_equal(
        forward, reverse.T
    )


@pytest.mark.parametrize(
    "matrix,expected",
    [
        (
            np.array([[0, 0.5], [0.5, 0]]),
            [1, 0.5, np.sqrt(0.5), -1, 1],
        ),
        (
            np.full((2, 2), 0.25),
            [0.5, 0.75, 0.5, 0, 2],
        ),
        (
            np.diag([0.5, 0.5]),
            [0, 1, np.sqrt(0.5), 1, 1],
        ),
        (
            np.array([[0, 0], [0, 1]]),
            [0, 1, 1, 1, 0],
        ),
        (
            np.array([[0.5, 0.5], [0, 0]]),
            [0.5, 0.75, np.sqrt(0.5), 1, 1],
        ),
    ],
)
def test_statistics_match_known_distributions(
    matrix, expected
):
    np.testing.assert_allclose(
        glcm_statistics(matrix),
        expected,
        atol=1e-12,
    )


@pytest.mark.parametrize(
    "offset",
    [
        (0, 0),
        (1,),
        (0.5, 1),
        (True, 1),
        (2, 2),
    ],
)
def test_invalid_or_empty_pair_offsets_are_rejected(offset):
    with pytest.raises(ValueError):
        glcm_matrix(
            np.zeros((2, 2), dtype=np.uint8),
            offset,
        )


@pytest.mark.parametrize(
    "codes",
    [
        np.zeros((2, 2), dtype=float),
        np.full((2, 2), -1),
        np.full((2, 2), 2),
        np.empty((0, 2), dtype=np.uint8),
        np.zeros((2, 2, 3), dtype=np.uint8),
    ],
)
def test_invalid_quantized_images_are_rejected(codes):
    with pytest.raises(ValueError):
        glcm_matrix(
            codes, (0, 1), levels=2
        )


@pytest.mark.parametrize(
    "matrix",
    [
        np.zeros((2, 2)),
        np.ones((2, 2)),
        np.zeros((2, 3)),
        np.array([[1.1, -0.1], [0, 0]]),
        np.array([[np.nan]]),
    ],
)
def test_invalid_probability_matrices_are_rejected(matrix):
    with pytest.raises(ValueError):
        glcm_statistics(matrix)


@pytest.mark.parametrize(
    "size", [64, 96, 128]
)
def test_constant_image_descriptor_at_required_resolutions(size):
    image = np.full(
        (size, size, 3),
        80,
        dtype=np.uint8,
    )

    vector = glcm_features(image)

    assert vector.shape == (GLCM_DIM,) == (40,)
    assert vector.dtype == np.float64

    np.testing.assert_allclose(
        vector.reshape(8, 5),
        np.tile([0, 1, 1, 1, 0], (8, 1)),
        atol=1e-12,
    )


def test_feature_names_match_offset_and_statistic_order():
    names = glcm_feature_names()

    assert len(names) == len(set(names)) == 40
    assert names[0] == "glcm.dr0.dc1.contrast"
    assert names[4] == "glcm.dr0.dc1.entropy"
    assert names[5] == "glcm.dr-1.dc1.contrast"
    assert names[-1] == "glcm.dr-2.dc-2.entropy"


def test_descriptor_is_deterministic_and_keeps_input():
    image = np.arange(
        6 * 8 * 3, dtype=np.uint8
    ).reshape(6, 8, 3)
    original = image.copy()

    first = glcm_features(image)

    assert np.isfinite(first).all()
    np.testing.assert_array_equal(
        first, glcm_features(image)
    )
    np.testing.assert_array_equal(
        image, original
    )


def test_small_descriptor_input_is_rejected():
    with pytest.raises(ValueError, match="at least 3"):
        glcm_features(np.zeros((2, 2)))
