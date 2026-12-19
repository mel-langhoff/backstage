import pytest
from PIL import Image

from night_school.dean.clarity import calculate_clarity


def test_sharp_edge():
    image = Image.new("L", (2, 1))
    image.putdata([0, 255])

    assert calculate_clarity(image) == 100.0


def test_soft_edge():
    image = Image.new("L", (3, 1))
    image.putdata([0, 128, 255])

    assert calculate_clarity(image) == pytest.approx(50.0)


@pytest.mark.parametrize("color", [0, 128, 255])
def test_solid_image_has_no_clarity(color):
    image = Image.new("L", (3, 3), color=color)

    assert calculate_clarity(image) == 0.0


def test_single_pixel_image():
    image = Image.new("L", (1, 1))

    assert calculate_clarity(image) == 0.0


def test_sharp_edge_with_flat_background():
    image = Image.new("L", (5, 1))
    image.putdata([0, 0, 255, 255, 255])

    assert calculate_clarity(image) == 100.0