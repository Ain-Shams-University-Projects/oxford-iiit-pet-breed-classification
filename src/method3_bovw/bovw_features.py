import numpy as np


def bovw_histogram(
    descriptors,
    vocabulary,
    descriptor_batch_size=1024,
):
    """Assign SIFT descriptors to visual words."""

    descriptors = np.asarray(
        descriptors,
        dtype=np.float32,
    )

    vocabulary = np.asarray(
        vocabulary,
        dtype=np.float32,
    )

    if (
        descriptors.ndim != 2
        or descriptors.shape[1] != 128
    ):
        raise ValueError(
            "descriptors must have shape (N, 128)"
        )

    if (
        vocabulary.ndim != 2
        or vocabulary.shape[0] == 0
        or vocabulary.shape[1] != 128
    ):
        raise ValueError(
            "vocabulary must have shape (K, 128)"
        )

    if (
        not np.isfinite(descriptors).all()
        or not np.isfinite(vocabulary).all()
    ):
        raise ValueError(
            "Inputs must contain finite values"
        )

    histogram = np.zeros(
        vocabulary.shape[0],
        dtype=np.float32,
    )

    if len(descriptors) == 0:
        return histogram

    vocabulary_norms = np.sum(
        vocabulary * vocabulary,
        axis=1,
    )

    for start in range(
        0,
        len(descriptors),
        descriptor_batch_size,
    ):
        stop = min(
            start + descriptor_batch_size,
            len(descriptors),
        )

        batch = descriptors[start:stop]

        distances = (
            np.sum(
                batch * batch,
                axis=1,
                keepdims=True,
            )
            + vocabulary_norms[None, :]
            - 2.0 * batch @ vocabulary.T
        )

        nearest_words = np.argmin(
            distances,
            axis=1,
        )

        histogram += np.bincount(
            nearest_words,
            minlength=len(vocabulary),
        ).astype(np.float32)

    total = float(histogram.sum())

    if total > 0:
        histogram /= total

    if (
        histogram.shape
        != (vocabulary.shape[0],)
        or histogram.dtype != np.float32
        or not np.isfinite(histogram).all()
    ):
        raise ValueError(
            "Invalid BoVW histogram"
        )

    return histogram
