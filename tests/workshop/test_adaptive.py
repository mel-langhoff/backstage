import numpy as np
import pytest

from PIL import Image

from night_school.workshop.adaptive import adaptive_threshold


def test_produces_binary_image():
    pixels = np.arange(
        256,
        dtype=np.uint8
    ).reshape(16, 16)

    image = Image.fromarray(pixels)

    result = adaptive_threshold(image)

    assert set(np.array(result).ravel()) <= {0, 255}


def test_preserves_dimensions():
    image = Image.new("RGB", (100, 200))

    result = adaptive_threshold(image)

    assert result.size == image.size


def test_removes_color():
    image = Image.new("RGB", (20, 20), "purple")

    result = adaptive_threshold(image)

    assert result.mode == "L"


def test_preserves_original():
    image = Image.new("L", (20, 20), 150)

    before = image.tobytes()

    adaptive_threshold(image)

    assert image.tobytes() == before


def test_white_background_stays_white():
    image = Image.new("L", (20, 20), 255)

    result = adaptive_threshold(image)

    assert result.getextrema() == (255, 255)


def test_black_regions_stay_black():
    image = Image.new("L", (20, 20), 0)

    result = adaptive_threshold(image)

    assert result.getextrema() == (0, 0)


def test_preserves_dark_line():
    image = Image.new("L", (50, 50), 220)

    image.paste(60, (24, 0, 26, 50))

    result = adaptive_threshold(image)

    assert result.getpixel((25, 25)) == 0
    assert result.getpixel((5, 25)) == 255


def test_detects_local_detail():
    image = Image.new("L", (100, 100), 180)

    image.paste(140, (49, 20, 51, 80))

    result = adaptive_threshold(
        image,
        radius=5,
        offset=10
    )

    assert result.getpixel((50, 50)) == 0
    assert result.getpixel((10, 50)) == 255


@pytest.mark.parametrize("radius", [0, -1])
def test_invalid_radius(radius):
    image = Image.new("L", (20, 20))

    with pytest.raises(ValueError):
        adaptive_threshold(image, radius=radius)


@pytest.mark.parametrize("offset", [-1, 256])
def test_invalid_offset(offset):
    image = Image.new("L", (20, 20))

    with pytest.raises(ValueError):
        adaptive_threshold(image, offset=offset)