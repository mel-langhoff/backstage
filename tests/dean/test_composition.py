import pytest
from PIL import Image, ImageDraw

from night_school.dean.composition import (
    calculate_utilization,
)


def test_blank_canvas():
    image = Image.new("L", (100, 100), color=255)

    assert calculate_utilization(image) == 0.0


def test_full_canvas():
    image = Image.new("L", (100, 100), color=0)

    assert calculate_utilization(image) == 100.0


def test_centered_rectangle():
    image = Image.new("L", (100, 100), color=255)

    draw = ImageDraw.Draw(image)
    draw.rectangle((25, 25, 74, 74), fill=0)

    assert calculate_utilization(image) == 25.0


def test_single_pixel():
    image = Image.new("L", (100, 100), color=255)
    image.putpixel((50, 50), 0)

    assert calculate_utilization(image) == pytest.approx(0.01)


def test_sparse_artwork_spans_canvas():
    image = Image.new("L", (100, 100), color=255)

    image.putpixel((0, 0), 0)
    image.putpixel((99, 99), 0)

    assert calculate_utilization(image) == 100.0