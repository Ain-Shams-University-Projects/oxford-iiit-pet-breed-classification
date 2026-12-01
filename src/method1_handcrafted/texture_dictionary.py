from src.method1_handcrafted.glcm_dictionary import glcm_feature_dictionary
from src.method1_handcrafted.lbp_dictionary import lbp_feature_dictionary
from src.preprocessing.pipeline import validate_config
from src.method1_handcrafted.texture_features import TEXTURE_DIM, texture_feature_names


def texture_feature_dictionary(config):
    config = validate_config(config)

    components = [
        lbp_feature_dictionary(config),
        glcm_feature_dictionary(config),
    ]

    definitions = components[0]["preprocessing_definitions"]

    if any(c["preprocessing_definitions"] != definitions for c in components):
        raise ValueError("Component preprocessing definitions differ")

    columns = []
    ranges = {}
    component_metadata = {}

    for component in components:
        name = component["feature_set"]
        start = len(columns)

        for column in component["columns"]:
            columns.append({
                **column,
                "component_index": column["index"],
                "index": len(columns),
            })

        ranges[name] = [start, len(columns)]

        component_metadata[name] = {
            key: value
            for key, value in component.items()
            if key not in {"columns", "preprocessing_definitions"}
        }

    if (
        len(columns) != TEXTURE_DIM
        or [c["index"] for c in columns] != list(range(TEXTURE_DIM))
        or [c["name"] for c in columns] != texture_feature_names()
        or len({c["name"] for c in columns}) != TEXTURE_DIM
    ):
        raise ValueError("Texture dictionary is inconsistent")

    return {
        "schema_version": 1,
        "feature_set": "texture",
        "feature_count": TEXTURE_DIM,
        "status": "Provisional baseline; no VAL selection yet",
        "feature_order": "LBP followed by GLCM",
        "component_column_ranges": ranges,
        "range_convention": "Zero-based, half-open [start, stop)",
        "vector_normalization": (
            "No additional normalization; retain component values"
        ),
        "preprocessing_definitions": definitions,
        "components": component_metadata,
        "columns": columns,
    }
