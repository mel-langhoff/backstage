from unittest.mock import Mock

import pytest
from PIL import Image

from night_school.dean.evaluator import StencilEvaluator
from night_school.dean.report import QualityReport


@pytest.fixture
def stencil():
    image = Image.new("L", (100, 100), 255)
    image.paste(0, (25, 25, 75, 75))
    return image


def test_evaluator_returns_quality_report(stencil):
    evaluator = StencilEvaluator()

    report = evaluator.evaluate(stencil)

    assert isinstance(report, QualityReport)


def test_evaluator_calculates_metrics(stencil):
    evaluator = StencilEvaluator()

    report = evaluator.evaluate(stencil)

    assert report.purity == pytest.approx(100.0)
    assert report.coverage == pytest.approx(25.0)
    assert report.blank is False
    assert report.density > 0
    assert report.clarity == pytest.approx(100.0)
    assert report.utilization == pytest.approx(25.0)


def test_blank_stencil_is_detected():
    evaluator = StencilEvaluator()
    image = Image.new("L", (100, 100), 255)

    report = evaluator.evaluate(image)

    assert report.blank is True
    assert report.coverage == 0.0


def test_evaluation_without_original(stencil):
    evaluator = StencilEvaluator()

    report = evaluator.evaluate(stencil)

    assert report.likeness is None


def test_evaluation_with_original(stencil):
    likeness_evaluator = Mock()
    likeness_evaluator.evaluate.return_value = 0.85

    evaluator = StencilEvaluator(
        likeness_evaluator=likeness_evaluator
    )

    original = Image.new("RGB", (100, 100))

    report = evaluator.evaluate(stencil, original)

    assert report.likeness == pytest.approx(0.85)

    likeness_evaluator.evaluate.assert_called_once_with(
        original,
        stencil
    )


def test_original_without_likeness_evaluator(stencil):
    evaluator = StencilEvaluator()
    original = Image.new("RGB", (100, 100))

    report = evaluator.evaluate(stencil, original)

    assert report.likeness is None


def test_configurable_purity_tolerance():
    image = Image.new("L", (100, 100), 10)

    strict = StencilEvaluator(purity_tolerance=0)
    tolerant = StencilEvaluator(purity_tolerance=20)

    assert strict.evaluate(image).purity == 0.0
    assert tolerant.evaluate(image).purity == 100.0