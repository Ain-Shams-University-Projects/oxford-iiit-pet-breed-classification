from src.method1_handcrafted.glcm_features import (
    CORRELATION_EPS, GLCM_DIM, GLCM_LEVELS, GLCM_OFFSETS,
    STAT_NAMES, glcm_feature_names,
)
from src.preprocessing.pipeline import (
    GAUSSIAN_SIGMA, KERNEL_SIZE, PIPELINE_ORDER, validate_config,
)


def glcm_feature_dictionary(config):
    config = validate_config(config)

    formulas = {
        "contrast": "sum(P[i,j] * (i-j)**2)",
        "homogeneity": "sum(P[i,j] / (1 + (i-j)**2))",
        "energy": "sqrt(sum(P[i,j]**2))",
        "correlation": (
            "sum(P[i,j]*(i-mu_i)*(j-mu_j))/(sigma_i*sigma_j); "
            "return 1 if either marginal std <= 1e-12"
        ),
        "entropy": "-sum(P[i,j]*log2(P[i,j])) over positive entries",
    }

    names = glcm_feature_names()
    columns = []

    for offset_index, (dr, dc) in enumerate(GLCM_OFFSETS):
        for stat_index, statistic in enumerate(STAT_NAMES):
            index = offset_index * len(STAT_NAMES) + stat_index

            columns.append({
                "index": index,
                "name": names[index],
                "method": "handcrafted",
                "subgroup": "glcm",
                "dtype": "float64",
                "preprocessing": config["name"],
                "resolution": [config["size"], config["size"]],
                "offset_row_col": [dr, dc],
                "statistic": statistic,
                "computation": formulas[statistic],
                "units": (
                    "bits" if statistic == "entropy" else
                    "quantized_level_squared" if statistic == "contrast"
                    else "dimensionless"
                ),
            })

    if len(columns) != GLCM_DIM:
        raise ValueError("GLCM dictionary length mismatch")

    return {
        "schema_version": 1,
        "feature_set": "glcm",
        "feature_count": GLCM_DIM,
        "status": "Provisional baseline; no VAL selection yet",
        "glcm_settings": {
            "levels": GLCM_LEVELS,
            "grayscale": "0.299*R + 0.587*G + 0.114*B",
            "quantization": (
                "gray8=floor(gray+0.5); q=floor(gray8*levels/256)"
            ),
            "offsets_row_col": [list(x) for x in GLCM_OFFSETS],
            "coordinate_system": "Rows increase downward; columns rightward",
            "distance": (
                "Grid steps 1 and 2; diagonal Euclidean distances "
                "are sqrt(2) and 2*sqrt(2)"
            ),
            "border": "Exclude out-of-image pairs; no padding",
            "symmetry": "C + C.T, including doubled diagonal counts",
            "normalization": "Divide each symmetric matrix by its total",
            "correlation_epsilon": CORRELATION_EPS,
            "correlation_zero_std_policy": 1.0,
            "feature_order": "Offset-major, then statistic order",
            "statistic_order": list(STAT_NAMES),
            "offset_aggregation": "None; retain all eight offsets",
            "vector_normalization": "None",
        },
        "preprocessing_definitions": {
            config["name"]: {
                "settings": config,
                "order": list(PIPELINE_ORDER),
                "resize": (
                    "Square; area if neither dimension grows, "
                    "otherwise bilinear"
                ),
                "filter_kernel_size": KERNEL_SIZE,
                "gaussian_sigma": GAUSSIAN_SIGMA,
                "filter_padding": "numpy reflect",
                "intensity_channel": "HSV V",
                "normalization": (
                    "clip(127.5+42.5*z,0,255); population std; "
                    "std<=1e-8 unchanged"
                ),
            }
        },
        "columns": columns,
    }
