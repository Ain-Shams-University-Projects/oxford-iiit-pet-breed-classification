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
    """Uniform-vote K-NN with deterministic nearest-neighbour tie breaks."""
    train = _feature_matrix(train_features, "train_features")
    query = _feature_matrix(query_features, "query_features")
    labels = np.asarray(train_labels)

    if (
        labels.ndim != 1
        or labels.shape[0] != train.shape[0]
        or labels.dtype.kind not in "iu"
    ):
        raise ValueError(
            "train_labels must contain one integer label per TRAIN row"
        )

    if train.shape[1] != query.shape[1]:
        raise ValueError("TRAIN and query feature counts differ")

    if k not in (3, 5, 9, 15) or k > len(train):
        raise ValueError("k must be 3, 5, 9, or 15 and not exceed TRAIN size")

    if distance not in {"euclidean", "cosine"}:
        raise ValueError("distance must be 'euclidean' or 'cosine'")

    if (
        isinstance(query_batch_size, bool)
        or not isinstance(query_batch_size, (int, np.integer))
        or query_batch_size < 1
    ):
        raise ValueError("query_batch_size must be a positive integer")

    predictions = np.empty(query.shape[0], dtype=labels.dtype)

    if distance == "euclidean":
        prepared_train = train
        train_terms = np.sum(train * train, axis=1)
    else:
        train_norms = np.linalg.norm(train, axis=1, keepdims=True)
        prepared_train = train / np.where(train_norms > 0, train_norms, 1.0)
        train_terms = None

    for start in range(0, len(query), query_batch_size):
        end = min(start + query_batch_size, len(query))
        batch = query[start:end]

        if distance == "euclidean":
            distances = (
                np.sum(batch * batch, axis=1, keepdims=True)
                + train_terms[None, :]
                - 2.0 * batch @ prepared_train.T
            )
            np.maximum(distances, 0.0, out=distances)
        else:
            query_norms = np.linalg.norm(batch, axis=1, keepdims=True)
            prepared_query = batch / np.where(
                query_norms > 0, query_norms, 1.0
            )
            distances = 1.0 - prepared_query @ prepared_train.T

        # Stable sorting preserves TRAIN index order for exact distance ties.
        nearest = np.argsort(
            distances,
            axis=1,
            kind="stable",
        )[:, :k]

        for row, neighbour_indices in enumerate(nearest):
            neighbour_labels = labels[neighbour_indices]
            classes, counts = np.unique(
                neighbour_labels,
                return_counts=True,
            )
            tied = set(classes[counts == counts.max()].tolist())

            # Neighbours are already nearest-first, so this implements
            # the required closest-neighbour vote tie break.
            predictions[start + row] = next(
                label for label in neighbour_labels if label in tied
            )

    return predictions

