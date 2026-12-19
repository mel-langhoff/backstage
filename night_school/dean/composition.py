import numpy as np
from PIL import Image


def calculate_utilization(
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

    rows, columns = np.where(foreground)

    if rows.size == 0:
        return 0.0

    top = rows.min()
    bottom = rows.max()
    left = columns.min()
    right = columns.max()

    width = right - left + 1
    height = bottom - top + 1

    bounding_area = width * height
    canvas_area = pixels.size

    return float(bounding_area / canvas_area * 100)