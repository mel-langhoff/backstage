import pytest
from PIL import Image

from night_school.dean.purity import calculate_purity


def test_pure_black_and_white_image():
    image = Image.new("L", (2, 2))
    image.putdata([0, 255, 0, 255])

    assert calculate_purity(image) == 100.0


def test_completely_gray_image():
    image = Image.new("L", (2, 2), color=128)

    assert calculate_purity(image) == 0.0


def test_mixed_image():
    image = Image.new("L", (3, 1))
    image.putdata([0, 128, 255])

    assert calculate_purity(image) == pytest.approx(66.6667)
    
def test_purity_with_tolerance():
    image = Image.new("L", (4, 1))
    image.putdata([5, 250, 10, 245])

    assert calculate_purity(
        image, tolerance=15
    ) == 100.0


def test_tolerance_excludes_middle_gray():
    image = Image.new("L", (3, 1))
    image.putdata([10, 128, 245])

    assert calculate_purity(
        image, tolerance=15
    ) == pytest.approx(66.6667)


@pytest.mark.parametrize("tolerance", [-1, 128, 255])
def test_invalid_tolerance(tolerance):
    image = Image.new("L", (1, 1))

    with pytest.raises(ValueError):
        calculate_purity(image, tolerance=tolerance)