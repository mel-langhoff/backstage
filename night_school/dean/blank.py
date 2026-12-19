from PIL import Image


def is_blank(
    image: Image.Image,
    tolerance: int = 10
) -> bool:

    if not 0 <= tolerance <= 255:
        raise ValueError(
            "Tolerance must be between 0 and 255."
        )

    grayscale = image.convert("L")

    darkest, lightest = grayscale.getextrema()

    tonal_range = lightest - darkest

    return tonal_range <= tolerance