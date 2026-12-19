import numpy as np


def cosine_similarity(
    first: np.ndarray,
    second: np.ndarray
) -> float:

    first = np.asarray(first, dtype=np.float64)
    second = np.asarray(second, dtype=np.float64)

    if first.ndim != 1 or second.ndim != 1:
        raise ValueError("Embeddings must be one-dimensional.")

    if first.shape != second.shape:
        raise ValueError("Embeddings must have matching dimensions.")

    if not np.isfinite(first).all():
        raise ValueError("First embedding contains invalid values.")

    if not np.isfinite(second).all():
        raise ValueError("Second embedding contains invalid values.")

    first_norm = np.linalg.norm(first)
    second_norm = np.linalg.norm(second)

    if first_norm == 0 or second_norm == 0:
        raise ValueError("Embeddings cannot be zero vectors.")

    similarity = np.dot(first, second) / (
        first_norm * second_norm
    )

    return float(np.clip(similarity, -1.0, 1.0))