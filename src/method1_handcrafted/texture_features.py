import numpy as np

from src.method1_handcrafted.glcm_features import GLCM_DIM, glcm_feature_names, glcm_features
from src.method1_handcrafted.lbp_features import LBP_DIM, lbp_feature_names, lbp_features

TEXTURE_DIM = LBP_DIM + GLCM_DIM


def texture_feature_names():
    return lbp_feature_names() + glcm_feature_names()


def texture_features(image):
    """Extract LBP followed by GLCM from one already preprocessed image."""
    vector = np.concatenate((lbp_features(image), glcm_features(image)))

    if vector.shape != (TEXTURE_DIM,) or not np.isfinite(vector).all():
        raise ValueError("Invalid texture descriptor")

    return vector
