import pytest

from PIL import Image

from night_school.workshop.binarize import fixed_threshold


def test_dark_pixel_becomes_black():
    image = Image.new("L", (1, 1), 50)

    result = fixed_threshold(image)

    assert result.getpixel((0, 0)) == 0


def test_light_pixel_becomes_white():
    image = Image.new("L", (1, 1), 200)

    result = fixed_threshold(image)

    assert result.getpixel((0, 0)) == 255


def test_custom_threshold():
    image = Image.new("L", (1, 1), 150)

    result = fixed_threshold(image, threshold=180)

    assert result.getpixel((0, 0)) == 0


def test_preserves_dimensions():
    image = Image.new("RGB", (100, 200))

    result = fixed_threshold(image)

    assert result.size == (100, 200)


def test_removes_color():
    image = Image.new("RGB", (10, 10), "purple")

    result = fixed_threshold(image)

    assert result.mode == "L"
    assert set(result.getdata()) <= {0, 255}


def test_preserves_original():
    image = Image.new("L", (10, 10), 150)

    before = image.tobytes()

    fixed_threshold(image)

    assert image.tobytes() == before


def test_threshold_boundary():
    image = Image.new("L", (1, 1), 128)

    result = fixed_threshold(image, threshold=128)

    assert result.getpixel((0, 0)) == 255


@pytest.mark.parametrize("threshold", [-1, 256])
def test_invalid_threshold(threshold):
    image = Image.new("L", (10, 10))

    with pytest.raises(ValueError):
        fixed_threshold(image, threshold=threshold)