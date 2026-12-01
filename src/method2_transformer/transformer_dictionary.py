import torch
import torchvision

from src.method2_transformer.transformer_features import (
    BACKBONE_NAME,
    FEATURE_DIM,
    IMAGENET_MEAN,
    IMAGENET_STD,
    INPUT_SIZE,
    WEIGHTS_NAME,
)


def transformer_feature_names():
    return [
        f"backbone.swin_t.feature_{index:03d}"
        for index in range(FEATURE_DIM)
    ]


def transformer_feature_dictionary():
    columns = []

    for index, name in enumerate(
        transformer_feature_names()
    ):
        columns.append(
            {
                "index": index,
                "name": name,
                "method": "pretrained_transformer",
                "subgroup": "swin_t_embedding",
                "computation": (
                    "Coordinate from the final pooled "
                    "Swin-Tiny embedding before its "
                    "ImageNet classification head"
                ),
                "dtype": "float32",
                "units": "learned_embedding_coordinate",
            }
        )

    return {
        "schema_version": 1,
        "feature_set": "transformer_backbone",
        "feature_count": FEATURE_DIM,
        "network": BACKBONE_NAME,
        "weights": WEIGHTS_NAME,
        "library": "torchvision",
        "torch_version": torch.__version__,
        "torchvision_version": torchvision.__version__,
        "frozen": True,
        "classification_head": "removed",
        "training": False,
        "fine_tuning": False,
        "input": {
            "colour_space": "RGB",
            "size": [INPUT_SIZE, INPUT_SIZE],
            "layout": "NCHW",
            "range_before_normalisation": [0.0, 1.0],
            "mean": IMAGENET_MEAN.tolist(),
            "std": IMAGENET_STD.tolist(),
            "resize": "direct 224x224",
        },
        "output": {
            "shape_per_image": [FEATURE_DIM],
            "dtype": "float32",
            "pooling": "Swin-Tiny final pooled embedding",
        },
        "columns": columns,
    }
