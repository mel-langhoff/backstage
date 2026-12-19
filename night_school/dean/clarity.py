import numpy as np
from PIL import Image


def calculate_clarity(image: Image.Image) -> float:
    grayscale = image.convert("L")
    pixels = np.array(grayscale, dtype=np.int16)

    horizontal = np.abs(np.diff(pixels, axis=1))
    vertical = np.abs(np.diff(pixels, axis=0))

    differences = np.concatenate(
        (horizontal.ravel(), vertical.ravel())
    )

    edges = differences[differences > 0]

    if edges.size == 0:
        return 0.0

    return float(edges.mean() / 255 * 100)