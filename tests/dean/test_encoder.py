from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from night_school.dean.encoder import ImageEncoder


MODEL_DIR = (
    Path(__file__).resolve().parents[2]
    / "models"
    / "dinov2-small"
)


@pytest.fixture(scope="module")
def encoder():
    return ImageEncoder(MODEL_DIR)


def test_embedding_dimensions(encoder):
    image = Image.new("RGB", (224, 224), "white")

    embedding = encoder.encode(image)

    assert embedding.shape == (384,)


def test_embedding_is_numpy_array(encoder):
    image = Image.new("RGB", (224, 224), "white")

    embedding = encoder.encode(image)

    assert isinstance(embedding, np.ndarray)


def test_embedding_contains_finite_values(encoder):
    image = Image.new("RGB", (224, 224), "white")

    embedding = encoder.encode(image)

    assert np.isfinite(embedding).all()


def test_grayscale_image_is_supported(encoder):
    image = Image.new("L", (224, 224), 128)

    embedding = encoder.encode(image)

    assert embedding.shape == (384,)


def test_identical_images_produce_identical_embeddings(encoder):
    image = Image.new("RGB", (224, 224), "white")

    first = encoder.encode(image)
    second = encoder.encode(image)

    np.testing.assert_allclose(
        first,
        second,
        rtol=1e-5,
        atol=1e-6
    )