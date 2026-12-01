import numpy as np

from src.method1_handcrafted.grayscale import grayscale_image


CELL_SIZE = 8
ORIENTATION_BINS = 9
BIN_WIDTH_DEGREES = 180.0 / ORIENTATION_BINS


def image_gradients(image):
    """Return horizontal and vertical float64 derivatives.

    Uses centered [-1, 0, 1] differences.
    Positive x points right; positive y points down.
    Reflection padding excludes repetition of the edge pixel.
    """
    gray = grayscale_image(image)

    if min(gray.shape) < 2:
        raise ValueError(
            "Gradient calculation requires at least "
            "two pixels along each axis"
        )

    padded = np.pad(
        gray,
        pad_width=1,
        mode="reflect",
    )

    gx = (
        padded[1:-1, 2:]
        - padded[1:-1, :-2]
    )

    gy = (
        padded[2:, 1:-1]
        - padded[:-2, 1:-1]
    )

    return gx, gy


def gradient_magnitude_orientation(image):
    """Return gradient magnitude and unsigned angles in degrees."""
    gx, gy = image_gradients(image)

    magnitude = np.hypot(gx, gy)

    orientation = (
        np.degrees(np.arctan2(gy, gx))
        % 180.0
    )

    return magnitude, orientation


def hog_cell_histograms(image):
    """Return unnormalized 8x8-cell orientation histograms.

    Output shape:
        (number_of_cell_rows, number_of_cell_columns, 9)

    Pixels vote into their containing spatial cell.
    Each magnitude is split linearly between two neighboring
    orientation bins, with circular wraparound.
    """
    magnitude, orientation = (
        gradient_magnitude_orientation(image)
    )

    height, width = magnitude.shape

    if (
        height % CELL_SIZE != 0
        or width % CELL_SIZE != 0
    ):
        raise ValueError(
            "Image height and width must be divisible by 8"
        )

    cell_rows = height // CELL_SIZE
    cell_columns = width // CELL_SIZE

    histograms = np.zeros(
        (cell_rows, cell_columns, ORIENTATION_BINS),
        dtype=np.float64,
    )

    # Convert degrees into positions along the bin axis.
    # Example: 30 degrees / 20 = position 1.5.
    bin_position = (
        orientation / BIN_WIDTH_DEGREES
    )

    lower_unwrapped = np.floor(
        bin_position
    ).astype(np.int64)

    upper_weight = (
        bin_position - lower_unwrapped
    )
    lower_weight = 1.0 - upper_weight

    lower_bin = (
        lower_unwrapped % ORIENTATION_BINS
    )
    upper_bin = (
        (lower_unwrapped + 1)
        % ORIENTATION_BINS
    )

    pixel_rows, pixel_columns = np.indices(
        (height, width)
    )

    cell_y = pixel_rows // CELL_SIZE
    cell_x = pixel_columns // CELL_SIZE

    np.add.at(
        histograms,
        (cell_y, cell_x, lower_bin),
        magnitude * lower_weight,
    )

    np.add.at(
        histograms,
        (cell_y, cell_x, upper_bin),
        magnitude * upper_weight,
    )

    return histograms
