import numpy as np


def _feature_matrix(values, name):
    matrix = np.asarray(values)

    if (
        matrix.ndim != 2
        or matrix.shape[0] == 0
        or matrix.shape[1] == 0
        or matrix.dtype.kind not in "uif"
    ):
        raise ValueError(
            f"{name} must be a nonempty "
            "numeric 2-D matrix"
        )

    matrix = matrix.astype(
        np.float64,
        copy=False,
    )

    if not np.isfinite(matrix).all():
        raise ValueError(
            f"{name} contains invalid values"
        )

    return matrix


def fit_standardizer(train_features):
    """Calculate scaling statistics from TRAIN only."""
    train = _feature_matrix(
        train_features,
        "train_features",
    )

    mean = train.mean(axis=0)
    standard_deviation = train.std(axis=0)

    # A constant column has zero standard deviation.
    # Dividing it by 1 keeps its standardized value at zero.
    safe_standard_deviation = np.where(
        standard_deviation > 0,
        standard_deviation,
        1.0,
    )

    return mean, safe_standard_deviation


def apply_standardizer(
    features,
    mean,
    standard_deviation,
):
    """Apply already-fitted TRAIN scaling statistics."""
    matrix = _feature_matrix(
        features,
        "features",
    )

    mean = np.asarray(
        mean,
        dtype=np.float64,
    )

    standard_deviation = np.asarray(
        standard_deviation,
        dtype=np.float64,
    )

    expected_shape = (matrix.shape[1],)

    if (
        mean.shape != expected_shape
        or standard_deviation.shape
        != expected_shape
        or not np.isfinite(mean).all()
        or not np.isfinite(
            standard_deviation
        ).all()
        or np.any(standard_deviation <= 0)
    ):
        raise ValueError(
            "Invalid standardizer statistics"
        )

    return (
        matrix - mean
    ) / standard_deviation


def predict_1nn_euclidean(
    train_features,
    train_labels,
    query_features,
    query_batch_size=128,
):
    """Predict labels using deterministic Euclidean 1-NN."""
    train = _feature_matrix(
        train_features,
        "train_features",
    )

    query = _feature_matrix(
        query_features,
        "query_features",
    )

    labels = np.asarray(train_labels)

    if (
        labels.ndim != 1
        or labels.shape[0] != train.shape[0]
        or labels.dtype.kind not in "iu"
    ):
        raise ValueError(
            "train_labels must contain one "
            "integer label per TRAIN row"
        )

    if train.shape[1] != query.shape[1]:
        raise ValueError(
            "TRAIN and query feature counts differ"
        )

    if (
        isinstance(query_batch_size, bool)
        or not isinstance(
            query_batch_size,
            (int, np.integer),
        )
        or query_batch_size < 1
    ):
        raise ValueError(
            "query_batch_size must be "
            "a positive integer"
        )

    predictions = np.empty(
        query.shape[0],
        dtype=labels.dtype,
    )

    train_squared_norms = np.sum(
        train * train,
        axis=1,
    )

    for start in range(
        0,
        query.shape[0],
        query_batch_size,
    ):
        end = min(
            start + query_batch_size,
            query.shape[0],
        )

        query_batch = query[start:end]

        query_squared_norms = np.sum(
            query_batch * query_batch,
            axis=1,
            keepdims=True,
        )

        squared_distances = (
            query_squared_norms
            + train_squared_norms[None, :]
            - 2.0 * query_batch @ train.T
        )

        # Floating-point rounding can create tiny
        # negative values such as -1e-14.
        np.maximum(
            squared_distances,
            0.0,
            out=squared_distances,
        )

        nearest_indices = np.argmin(
            squared_distances,
            axis=1,
        )

        predictions[start:end] = labels[
            nearest_indices
        ]

    return predictions
def predict_knn(
    train_features,
    train_labels,
    query_features,
    k,
    distance="euclidean",
    query_batch_size=64,
):
    train = np.asarray(
        train_features,
        dtype=np.float64,
    )

    query = np.asarray(
        query_features,
        dtype=np.float64,
    )

    labels = np.asarray(train_labels)

    if k not in (3, 5, 9, 15):
        raise ValueError(
            "k must be 3, 5, 9, or 15"
        )

    if distance not in (
        "euclidean",
        "cosine",
    ):
        raise ValueError(
            "distance must be euclidean or cosine"
        )

    if k > len(train):
        raise ValueError(
            "k cannot exceed TRAIN size"
        )

    predictions = np.empty(
        len(query),
        dtype=labels.dtype,
    )

    if distance == "cosine":
        train_norms = np.linalg.norm(
            train,
            axis=1,
            keepdims=True,
        )

        train_norms = np.where(
            train_norms == 0,
            1.0,
            train_norms,
        )

        prepared_train = (
            train / train_norms
        )

    for start in range(
        0,
        len(query),
        query_batch_size,
    ):
        end = min(
            start + query_batch_size,
            len(query),
        )

        batch = query[start:end]

        if distance == "euclidean":
            distances = np.sum(
                (
                    batch[:, None, :]
                    - train[None, :, :]
                ) ** 2,
                axis=2,
            )

        else:
            query_norms = np.linalg.norm(
                batch,
                axis=1,
                keepdims=True,
            )

            query_norms = np.where(
                query_norms == 0,
                1.0,
                query_norms,
            )

            prepared_query = (
                batch / query_norms
            )

            distances = (
                1.0
                - prepared_query
                @ prepared_train.T
            )

        nearest = np.argsort(
            distances,
            axis=1,
            kind="stable",
        )[:, :k]

        for row, neighbour_indices in enumerate(
            nearest
        ):
            neighbour_labels = labels[
                neighbour_indices
            ]

            classes, counts = np.unique(
                neighbour_labels,
                return_counts=True,
            )

            maximum_count = counts.max()

            tied_classes = classes[
                counts == maximum_count
            ]

            # Neighbours are ordered nearest first.
            # The closest neighbour breaks a vote tie.
            for neighbour_label in neighbour_labels:
                if neighbour_label in tied_classes:
                    predictions[start + row] = (
                        neighbour_label
                    )
                    break

    return predictions