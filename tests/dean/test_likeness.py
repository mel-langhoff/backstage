from unittest.mock import Mock

import numpy as np
import pytest
from PIL import Image

from night_school.dean.likeness import LikenessEvaluator


@pytest.fixture
def encoder():
    return Mock()


@pytest.fixture
def evaluator(encoder):
    return LikenessEvaluator(encoder)


def test_identical_features(evaluator, encoder):
    encoder.encode.side_effect = [
        np.array([1.0, 2.0]),
        np.array([1.0, 2.0])
    ]

    original = Image.new("RGB", (100, 100))
    stencil = Image.new("L", (100, 100))

    score = evaluator.evaluate(original, stencil)

    assert score == pytest.approx(1.0)


def test_different_features(evaluator, encoder):
    encoder.encode.side_effect = [
        np.array([1.0, 0.0]),
        np.array([0.0, 1.0])
    ]

    original = Image.new("RGB", (100, 100))
    stencil = Image.new("L", (100, 100))

    score = evaluator.evaluate(original, stencil)

    assert score == pytest.approx(0.0)


def test_both_images_are_encoded(evaluator, encoder):
    encoder.encode.return_value = np.array([1.0, 2.0])

    original = Image.new("RGB", (100, 100))
    stencil = Image.new("L", (100, 100))

    evaluator.evaluate(original, stencil)

    assert encoder.encode.call_count == 2

    encoder.encode.assert_any_call(original)
    encoder.encode.assert_any_call(stencil)


def test_encoder_failure_is_propagated(evaluator, encoder):
    encoder.encode.side_effect = RuntimeError(
        "Encoding failed"
    )

    image = Image.new("RGB", (100, 100))

    with pytest.raises(RuntimeError, match="Encoding failed"):
        evaluator.evaluate(image, image)