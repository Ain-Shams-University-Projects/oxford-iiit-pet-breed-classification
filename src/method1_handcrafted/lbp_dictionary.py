import numpy as np

from src.method1_handcrafted.lbp_features import (
    GRID_COLS,
    GRID_ROWS,
    LBP_BINS,
    LBP_DIM,
    LBP_NEIGHBOURS,
    LBP_RADIUS,
    TIE_EPS,
    lbp_feature_names,
)
from src.preprocessing.pipeline import (
    GAUSSIAN_SIGMA,
    KERNEL_SIZE,
    PIPELINE_ORDER,
    validate_config,
)


def lbp_feature_dictionary(config):
    config = validate_config(config)
    side = config["size"] - 2

    rows = np.linspace(
        0, side, GRID_ROWS + 1, dtype=int
    )
    cols = np.linspace(
        0, side, GRID_COLS + 1, dtype=int
    )

    columns = []

    for index, name in enumerate(lbp_feature_names()):
        group, label = divmod(index, LBP_BINS)

        if group == 0:
            region = "global"
            row, col = None, None
            bounds = [0, side, 0, side]
        else:
            row, col = divmod(
                group - 1, GRID_COLS
            )
            region = "grid"
            bounds = [
                int(rows[row]),
                int(rows[row + 1]),
                int(cols[col]),
                int(cols[col + 1]),
            ]

        columns.append({
            "index": index,
            "name": name,
            "method": "handcrafted",
            "subgroup": "lbp",
            "dtype": "float64",
            "preprocessing": config["name"],
            "resolution": [
                config["size"], config["size"]
            ],
            "region": region,
            "grid_row": row,
            "grid_col": col,
            "region_bounds": bounds,
            "lbp_label": label,
            "pattern": (
                f"Uniform pattern with {label} one bits"
                if label < 9
                else (
                    "Nonuniform pattern: more than "
                    "two circular transitions"
                )
            ),
            "computation": (
                f"Count of label {label} divided by "
                "the number of valid LBP centres "
                "in this region"
            ),
            "units": "pixel_fraction",
        })

    if len(columns) != LBP_DIM:
        raise ValueError(
            "Dictionary length does not match LBP_DIM"
        )

    return {
        "schema_version": 1,
        "feature_set": "lbp",
        "feature_count": LBP_DIM,
        "status": (
            "Provisional baseline; no VAL selection yet"
        ),
        "lbp_settings": {
            "neighbours": LBP_NEIGHBOURS,
            "radius": LBP_RADIUS,
            "sampling": (
                "Circular; bilinear interpolation"
            ),
            "bit_order": [
                "E", "NE", "N", "NW",
                "W", "SW", "S", "SE",
            ],
            "comparison": (
                f"neighbour >= centre - {TIE_EPS}"
            ),
            "grayscale": (
                "0.299*R + 0.587*G + 0.114*B; "
                "float64 on 0-255 scale"
            ),
            "mapping": (
                "riu2: number of one bits "
                "if transitions<=2; otherwise 9"
            ),
            "border": (
                "Discard one outer pixel; no LBP padding"
            ),
            "map_shape": [side, side],
            "map_origin_in_input_image": [1, 1],
            "grid": [GRID_ROWS, GRID_COLS],
            "grid_edges": (
                "floor(i*map_dimension/4), "
                "including both endpoints"
            ),
            "region_bounds_order": [
                "row_start", "row_stop",
                "col_start", "col_stop",
            ],
            "bounds_convention": (
                "Half-open coordinates in the valid LBP map"
            ),
            "feature_order": (
                "Global histogram, then grid cells "
                "in row-major order"
            ),
            "normalization": (
                "Each of 17 histograms sums to one; "
                "full vector sums to 17"
            ),
        },
        "preprocessing_definitions": {
            config["name"]: {
                "settings": config,
                "order": list(PIPELINE_ORDER),
                "resize": (
                    "Square; area if neither dimension "
                    "grows, otherwise bilinear"
                ),
                "filter_kernel_size": KERNEL_SIZE,
                "gaussian_sigma": GAUSSIAN_SIGMA,
                "filter_padding": "numpy reflect",
                "intensity_channel": "HSV V",
                "normalization": (
                    "clip(127.5+42.5*z,0,255); "
                    "population std; "
                    "std<=1e-8 unchanged"
                ),
            }
        },
        "columns": columns,
    }
