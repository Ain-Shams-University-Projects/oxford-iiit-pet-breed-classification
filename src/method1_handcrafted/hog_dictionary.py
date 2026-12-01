from itertools import product

import numpy as np

from src.method1_handcrafted.hog_cells import (
    CELL_SIZE,
    ORIENTATION_BINS,
    BIN_WIDTH_DEGREES,
)
from src.method1_handcrafted.hog_features import (
    BLOCK_SIZE,
    NORMALIZATION_EPS,
    HYS_CLIP,
    POOL_GRID,
)
from src.preprocessing.pipeline import (
    GAUSSIAN_SIGMA,
    KERNEL_SIZE,
    PIPELINE_ORDER,
    validate_config,
)


def _coordinates(size, pooled):
    """Yield coordinates in exactly the extractor's vector order."""
    if type(size) is not int or size not in (64, 96, 128):
        raise ValueError(
            "size must be 64, 96, or 128"
        )

    if type(pooled) is not bool:
        raise ValueError(
            "pooled must be a boolean"
        )

    grid = (
        POOL_GRID
        if pooled
        else size // CELL_SIZE - BLOCK_SIZE + 1
    )

    return product(
        range(grid),
        range(grid),
        range(BLOCK_SIZE),
        range(BLOCK_SIZE),
        range(ORIENTATION_BINS),
    )


def _feature_name(coordinates, pooled):
    row, column, cell_row, cell_column, bin_index = (
        coordinates
    )

    if pooled:
        prefix = (
            f"pooled_hog.pr{row:02d}.pc{column:02d}"
        )
    else:
        prefix = (
            f"hog.br{row:02d}.bc{column:02d}"
        )

    return (
        f"{prefix}"
        f".cr{cell_row}.cc{cell_column}"
        f".bin_{bin_index:02d}"
    )


def hog_feature_names(size, pooled=False):
    """Return names matching full or pooled HOG vector order."""
    return [
        _feature_name(coordinates, pooled)
        for coordinates in _coordinates(size, pooled)
    ]


def hog_feature_dictionary(config, pooled=False):
    """Describe every full-HOG or pooled-HOG column.

    Pooled bounds use half-open coordinates in the block grid:
        [row_start, row_stop, column_start, column_stop]
    """
    config = validate_config(config)
    size = config["size"]

    coordinates = list(
        _coordinates(size, pooled)
    )

    subgroup = (
        "pooled_hog" if pooled else "hog"
    )

    block_axis = (
        size // CELL_SIZE - BLOCK_SIZE + 1
    )

    groups = np.array_split(
        np.arange(block_axis),
        POOL_GRID,
    )

    columns = []

    for index, position in enumerate(coordinates):
        row, column, cell_row, cell_column, bin_index = (
            position
        )

        entry = {
            "index": index,
            "name": _feature_name(position, pooled),
            "method": "handcrafted",
            "subgroup": subgroup,
            "dtype": "float64",
            "preprocessing": config["name"],
            "resolution": [size, size],
            "local_cell_row_col": [
                cell_row,
                cell_column,
            ],
            "orientation_bin": bin_index,
            "orientation_bin_center_degrees": (
                bin_index * BIN_WIDTH_DEGREES
            ),
            "units": "dimensionless",
        }

        if pooled:
            rows = groups[row]
            columns_in_region = groups[column]

            entry.update({
                "pooled_region_row_col": [
                    row,
                    column,
                ],
                "block_grid_bounds": [
                    int(rows[0]),
                    int(rows[-1]) + 1,
                    int(columns_in_region[0]),
                    int(columns_in_region[-1]) + 1,
                ],
                "computation": (
                    "Mean of this local-cell/bin coordinate "
                    "across L2-Hys-normalized blocks in the "
                    "specified region; no final renormalization"
                ),
            })
        else:
            entry.update({
                "block_row_col": [row, column],
                "image_cell_row_col": [
                    row + cell_row,
                    column + cell_column,
                ],
                "computation": (
                    "This local-cell/bin coordinate after "
                    "L2-Hys normalization of its 2x2-cell block"
                ),
            })

        columns.append(entry)

    return {
        "schema_version": 1,
        "feature_set": subgroup,
        "feature_count": len(columns),
        "status": (
            "Provisional configuration; no VAL selection yet"
        ),
        "feature_order": (
            "Region row, region column, local cell row, "
            "local cell column, orientation bin"
            if pooled
            else
            "Block row, block column, local cell row, "
            "local cell column, orientation bin"
        ),
        "hog_settings": {
            "grayscale": (
                "0.299*R + 0.587*G + 0.114*B; "
                "float64 on scale 0-255"
            ),
            "derivative": (
                "Centered [-1,0,1] differences"
            ),
            "derivative_padding": (
                "NumPy reflect, excluding edge repetition"
            ),
            "coordinate_system": (
                "Rows increase downward; columns rightward"
            ),
            "orientation": (
                "Unsigned degrees modulo 180"
            ),
            "orientation_bins": ORIENTATION_BINS,
            "bin_width_degrees": BIN_WIDTH_DEGREES,
            "orientation_voting": (
                "Magnitude-weighted circular linear "
                "interpolation between neighboring bin centers"
            ),
            "cell_size_pixels": [
                CELL_SIZE,
                CELL_SIZE,
            ],
            "spatial_voting": (
                "Each pixel belongs to one spatial cell"
            ),
            "block_size_cells": [
                BLOCK_SIZE,
                BLOCK_SIZE,
            ],
            "block_stride_cells": [1, 1],
            "block_grid_shape": [
                block_axis,
                block_axis,
            ],
            "normalization": (
                "v/sqrt(sum(v*v)+epsilon**2); "
                "clip; repeat L2 normalization"
            ),
            "epsilon": NORMALIZATION_EPS,
            "intermediate_clip": HYS_CLIP,
            "zero_block_policy": (
                "Zero blocks remain zero"
            ),
            "pooling": (
                {
                    "grid": [POOL_GRID, POOL_GRID],
                    "partition": (
                        "np.array_split along each block-grid "
                        "axis; earlier groups receive extra blocks"
                    ),
                    "aggregation": (
                        "Arithmetic mean per coordinate"
                    ),
                    "bounds_convention": (
                        "Zero-based half-open block-grid bounds"
                    ),
                    "final_normalization": "None",
                }
                if pooled
                else None
            ),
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
