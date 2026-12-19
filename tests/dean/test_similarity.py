import numpy as np
import pytest

from night_school.dean.similarity import cosine_similarity


def test_identical_embeddings():
    first = np.array([1.0, 2.0, 3.0])
    second = np.array([1.0, 2.0, 3.0])

    assert cosine_similarity(first, second) == pytest.approx(1.0)


def test_opposite_embeddings():
    first = np.array([1.0, 2.0, 3.0])
    second = np.array([-1.0, -2.0, -3.0])

    assert cosine_similarity(first, second) == pytest.approx(-1.0)


def test_orthogonal_embeddings():
    first = np.array([1.0, 0.0])
    second = np.array([0.0, 1.0])

    assert cosine_similarity(first, second) == pytest.approx(0.0)


def test_different_magnitudes():
    first = np.array([1.0, 2.0])
    second = np.array([10.0, 20.0])

    assert cosine_similarity(first, second) == pytest.approx(1.0)


def test_zero_embedding():
    first = np.array([0.0, 0.0])
    second = np.array([1.0, 2.0])

    with pytest.raises(ValueError):
        cosine_similarity(first, second)


def test_mismatched_dimensions():
    first = np.array([1.0, 2.0])
    second = np.array([1.0, 2.0, 3.0])

    with pytest.raises(ValueError):
        cosine_similarity(first, second)


def test_nonfinite_embedding():
    first = np.array([np.nan, 1.0])
    second = np.array([1.0, 2.0])

    with pytest.raises(ValueError):
        cosine_similarity(first, second)