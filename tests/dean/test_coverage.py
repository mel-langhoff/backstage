import pytest
from PIL import Image

from night_school.dean.coverage import calculate_coverage


def test_blank_white_image():
    image = Image.new("L", (2, 2), color=255)

    assert calculate_coverage(image) == 0.0


def test_solid_black_image():
    image = Image.new("L", (2, 2), color=0)

    assert calculate_coverage(image) == 100.0


def test_half_covered_image():
    image = Image.new("L", (2, 2))
    image.putdata([0, 255, 0, 255])

    assert calculate_coverage(image) == 50.0


def test_coverage_with_threshold():
    image = Image.new("L", (4, 1))
    image.putdata([0, 100, 200, 255])

    assert calculate_coverage(
        image, threshold=128
    ) == 50.0


@pytest.mark.parametrize("threshold", [-1, 256])
def test_invalid_threshold(threshold):
    image = Image.new("L", (1, 1))

    with pytest.raises(ValueError):
        calculate_coverage(image, threshold=threshold)