import pytest
from PIL import Image

from night_school.dean.density import calculate_density


@pytest.mark.parametrize("color", [0, 255])
def test_solid_image_has_no_density(color):
    image = Image.new("L", (2, 2), color=color)

    assert calculate_density(image) == 0.0


def test_checkerboard_has_maximum_density():
    image = Image.new("L", (2, 2))
    image.putdata([0, 255, 255, 0])

    assert calculate_density(image) == 100.0


def test_vertical_split_has_medium_density():
    image = Image.new("L", (2, 2))
    image.putdata([0, 255, 0, 255])

    assert calculate_density(image) == 50.0


def test_single_pixel_has_no_density():
    image = Image.new("L", (1, 1))

    assert calculate_density(image) == 0.0