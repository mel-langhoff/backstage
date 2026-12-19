import numpy as np
from PIL import Image


def calculate_density(
    image: Image.Image,
    threshold: int = 128
) -> float:

    if not 0 <= threshold <= 255:
        raise ValueError(
            "Threshold must be between 0 and 255."
        )

    grayscale = image.convert("L")
    pixels = np.array(grayscale)

    binary = pixels < threshold

    horizontal = binary[:, 1:] != binary[:, :-1]
    vertical = binary[1:, :] != binary[:-1, :]

    transitions = (
        horizontal.sum() + vertical.sum()
    )

    comparisons = (
        horizontal.size + vertical.size
    )

    if comparisons == 0:
        return 0.0

    return float(transitions / comparisons * 100)