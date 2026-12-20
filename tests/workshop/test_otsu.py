import numpy as np

from PIL import Image

from night_school.workshop.binarize import (
    calculate_otsu_threshold,
    otsu_threshold
)


def test_threshold_separates_dark_and_light():
    pixels = np.array(
        [[20, 40, 200, 220]],
        dtype=np.uint8
    )

    image = Image.fromarray(pixels)

    threshold = calculate_otsu_threshold(image)

    assert 40 < threshold <= 200


def test_otsu_produces_binary_image():
    pixels = np.arange(
        256,
        dtype=np.uint8
    ).reshape(16, 16)

    image = Image.fromarray(pixels)

    result = otsu_threshold(image)

    assert set(np.array(result).ravel()) == {0, 255}


def test_preserves_dimensions():
    image = Image.new("RGB", (100, 200))

    result = otsu_threshold(image)

    assert result.size == image.size


def test_removes_color():
    image = Image.new("RGB", (10, 10), "purple")

    result = otsu_threshold(image)

    assert result.mode == "L"


def test_preserves_original():
    image = Image.new("L", (10, 10), 150)

    before = image.tobytes()

    otsu_threshold(image)

    assert image.tobytes() == before


def test_all_white_image():
    image = Image.new("L", (10, 10), 255)

    result = otsu_threshold(image)

    assert result.getextrema() == (255, 255)


def test_all_black_image():
    image = Image.new("L", (10, 10), 0)

    result = otsu_threshold(image)

    assert result.getextrema() == (0, 0)


def test_uniform_gray_uses_default_threshold():
    image = Image.new("L", (10, 10), 150)

    assert calculate_otsu_threshold(image) == 128


def test_threshold_is_integer():
    image = Image.new("L", (10, 10), 100)

    assert isinstance(
        calculate_otsu_threshold(image),
        int
    )