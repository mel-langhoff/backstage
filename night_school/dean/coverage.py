import numpy as np
from PIL import Image


def calculate_coverage(
    image: Image.Image,
    threshold: int = 128
) -> float:

    if not 0 <= threshold <= 255:
        raise ValueError(
            "Threshold must be between 0 and 255."
        )

    grayscale = image.convert("L")
    pixels = np.array(grayscale)

    foreground = pixels < threshold

    return float(foreground.mean() * 100)