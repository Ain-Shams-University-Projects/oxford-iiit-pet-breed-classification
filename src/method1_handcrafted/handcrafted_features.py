import numpy as np

from src.method1_handcrafted.colour_features import (
    COLOUR_DIM,
    colour_feature_names,
    colour_features,
)
from src.method1_handcrafted.glcm_features import GLCM_DIM
from src.method1_handcrafted.hog_cells import CELL_SIZE
from src.method1_handcrafted.hog_dictionary import hog_feature_names
from src.method1_handcrafted.hog_features import (
    BLOCK_SIZE,
    BLOCK_DIM,
    POOLED_HOG_DIM,
    hog_blocks,
    pool_hog_blocks,
)
from src.method1_handcrafted.lbp_features import LBP_DIM
from src.method1_handcrafted.texture_features import (
    texture_feature_names,
    texture_features,
)


def _validate_size(size):
    if type(size) is not int or size not in (64, 96, 128):
        raise ValueError(
            "size must be 64, 96, or 128"
        )

    return size


def handcrafted_feature_slices(size):
    """Return zero-based half-open subgroup column ranges."""
    size = _validate_size(size)

    block_axis = (
        size // CELL_SIZE - BLOCK_SIZE + 1
    )

    dimensions = {
        "colour": COLOUR_DIM,
        "lbp": LBP_DIM,
        "glcm": GLCM_DIM,
        "hog": block_axis * block_axis * BLOCK_DIM,
        "pooled_hog": POOLED_HOG_DIM,
    }

    ranges = {}
    start = 0

    for subgroup, dimension in dimensions.items():
        stop = start + dimension

        ranges[subgroup] = [start, stop]
        start = stop

    return ranges


def handcrafted_feature_names(size):
    """Return names in the combined extractor's column order."""
    size = _validate_size(size)

    return (
        colour_feature_names()
        + texture_feature_names()
        + hog_feature_names(size, pooled=False)
        + hog_feature_names(size, pooled=True)
    )


def handcrafted_features(image):
    """Extract all handcrafted features from a preprocessed RGB image.

    Supported square resolutions:
        64, 96, 128.

    Order:
        colour, LBP, GLCM, HOG, pooled HOG.

    No additional preprocessing, fitting, or normalization occurs.
    """
    array = np.asarray(image)

    if (
        array.ndim != 3
        or array.shape[2] != 3
        or array.shape[0] != array.shape[1]
    ):
        raise ValueError(
            "Expected a square preprocessed RGB image"
        )

    size = _validate_size(array.shape[0])

    colour = colour_features(array)
    texture = texture_features(array)

    # Calculate normalized blocks once, then reuse them
    # for both full HOG and pooled HOG.
    blocks = hog_blocks(array)

    vector = np.concatenate(
        (
            colour,
            texture,
            blocks.ravel(),
            pool_hog_blocks(blocks),
        )
    )

    ranges = handcrafted_feature_slices(size)
    expected_dimension = ranges["pooled_hog"][1]

    if (
        vector.shape != (expected_dimension,)
        or vector.dtype != np.float64
        or not np.isfinite(vector).all()
    ):
        raise ValueError(
            "Invalid combined handcrafted descriptor"
        )

    return vector
