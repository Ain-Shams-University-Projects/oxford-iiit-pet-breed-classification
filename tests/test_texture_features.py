import numpy as np
import pytest

from src.method1_handcrafted.glcm_features import glcm_feature_names, glcm_features
from src.method1_handcrafted.lbp_features import lbp_feature_names, lbp_features
from src.method1_handcrafted.texture_dictionary import texture_feature_dictionary
from src.method1_handcrafted.texture_features import (
    TEXTURE_DIM, texture_feature_names, texture_features,
) 


@pytest.mark.parametrize("size", [64, 96, 128])
def test_component_order_and_input_unchanged(size):
    image = np.random.default_rng(480).uniform(
        0, 255, (size, size, 3)
    )
    original = image.copy()

    vector = texture_features(image)

    assert TEXTURE_DIM == 210
    assert vector.shape == (210,)
    assert vector.dtype == np.float64

    np.testing.assert_array_equal(vector[:170], lbp_features(image))
    np.testing.assert_array_equal(vector[170:], glcm_features(image))
    np.testing.assert_array_equal(image, original)


@pytest.mark.parametrize("size", [64, 96, 128])
def test_dictionary_combines_indices_and_preserves_settings(size):
    config = {
        "name": f"baseline_{size}",
        "size": size,
        "filter": "none",
        "contrast": "none",
        "normalize": False,
    }
    original = config.copy()

    dictionary = texture_feature_dictionary(config)
    columns = dictionary["columns"]

    assert dictionary["feature_count"] == 210
    assert dictionary["component_column_ranges"] == {
        "lbp": [0, 170],
        "glcm": [170, 210],
    }

    assert [c["index"] for c in columns] == list(range(210))
    assert [c["name"] for c in columns] == texture_feature_names()

    assert [
        c["component_index"] for c in columns[:170]
    ] == list(range(170))

    assert [
        c["component_index"] for c in columns[170:]
    ] == list(range(40))

    assert all(c["resolution"] == [size, size] for c in columns)
    assert all(c["preprocessing"] == config["name"] for c in columns)

    assert (
        dictionary["components"]["glcm"]["glcm_settings"]["levels"]
        == 16
    )
    assert (
        dictionary["components"]["lbp"]["lbp_settings"]["grid"]
        == [4, 4]
    )

    assert config == original


def test_feature_names_are_unique_and_in_component_order():
    names = texture_feature_names()

    assert names == lbp_feature_names() + glcm_feature_names()
    assert len(names) == len(set(names)) == 210

    assert names[169] == "lbp.grid.r3.c3.bin_09"
    assert names[170] == "glcm.dr0.dc1.contrast"


def test_constant_image_retains_both_component_conventions():
    vector = texture_features(np.full((64, 64, 3), 80.0))

    expected_histograms = np.zeros((17, 10))
    expected_histograms[:, 8] = 1

    np.testing.assert_array_equal(
        vector[:170].reshape(17, 10),
        expected_histograms,
    )
    np.testing.assert_allclose(
        vector[170:].reshape(8, 5),
        np.tile([0, 1, 1, 1, 0], (8, 1)),
    )


def test_image_too_small_for_lbp_grid_is_rejected():
    with pytest.raises(ValueError):
        texture_features(np.zeros((5, 5, 3)))