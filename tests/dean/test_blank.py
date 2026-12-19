import pytest
from PIL import Image, ImageDraw

from night_school.dean.blank import is_blank


@pytest.mark.parametrize("color", [0, 128, 255])
def test_uniform_image_is_blank(color):
    image = Image.new("L", (100, 100), color=color)

    assert is_blank(image) is True


def test_sparse_artwork_is_not_blank():
    image = Image.new("L", (100, 100), color=255)

    draw = ImageDraw.Draw(image)
    draw.rectangle((45, 45, 54, 54), fill=0)

    assert is_blank(image) is False


def test_normal_artwork_is_not_blank():
    image = Image.new("L", (100, 100), color=255)

    draw = ImageDraw.Draw(image)
    draw.rectangle((25, 25, 74, 74), fill=0)

    assert is_blank(image) is False


def test_nearly_uniform_image_is_blank():
    image = Image.new("L", (2, 2))
    image.putdata([250, 252, 253, 255])

    assert is_blank(image) is True


def test_sparse_white_artwork_is_not_blank():
    image = Image.new("L", (100, 100), color=0)

    draw = ImageDraw.Draw(image)
    draw.rectangle((45, 45, 54, 54), fill=255)

    assert is_blank(image) is False


@pytest.mark.parametrize("tolerance", [-1, 256])
def test_invalid_tolerance(tolerance):
    image = Image.new("L", (10, 10))

    with pytest.raises(ValueError):
        is_blank(image, tolerance=tolerance)