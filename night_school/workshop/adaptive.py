import numpy as np

from PIL import Image, ImageFilter


def adaptive_threshold(
    image: Image.Image,
    radius: int = 7,
    offset: int = 10
) -> Image.Image:

    if radius < 1:
        raise ValueError(
            "Radius must be at least 1."
        )

    if not 0 <= offset <= 255:
        raise ValueError(
            "Offset must be between 0 and 255."
        )

    grayscale = image.convert("L")

    local_average = grayscale.filter(
        ImageFilter.BoxBlur(radius)
    )

    pixels = np.array(
        grayscale,
        dtype=np.float32
    )

    averages = np.array(
        local_average,
        dtype=np.float32
    )

    thresholds = averages - offset

    binary = np.where(
        pixels < thresholds,
        0,
        255
    )

    # Preserve existing solid black regions.
    binary[pixels == 0] = 0

    return Image.fromarray(
        binary.astype(np.uint8)
    )