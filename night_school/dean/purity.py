import numpy as np
from PIL import Image


def calculate_purity(
    image: Image.Image,
    tolerance: int = 0
) -> float:

    if not 0 <= tolerance <= 127:
        raise ValueError(
            "Tolerance must be between 0 and 127."
        )

    grayscale = image.convert("L")
    pixels = np.array(grayscale)

    near_black = pixels <= tolerance
    near_white = pixels >= (255 - tolerance)

    pure_pixels = near_black | near_white

    return float(pure_pixels.mean() * 100)