import numpy as np

from PIL import Image


def fixed_threshold(
    image: Image.Image,
    threshold: int = 128
) -> Image.Image:

    if not 0 <= threshold <= 255:
        raise ValueError(
            "Threshold must be between 0 and 255."
        )

    grayscale = image.convert("L")

    pixels = np.array(grayscale)

    binary = np.where(
        pixels < threshold,
        0,
        255
    ).astype(np.uint8)

    return Image.fromarray(binary)


def calculate_otsu_threshold(
    image: Image.Image
) -> int:

    pixels = np.array(
        image.convert("L")
    )

    histogram = np.bincount(
        pixels.ravel(),
        minlength=256
    ).astype(np.float64)

    total_pixels = pixels.size

    intensity_levels = np.arange(256)

    total_intensity = np.dot(
        intensity_levels,
        histogram
    )

    background_weight = 0.0
    background_sum = 0.0

    best_variance = -1.0
    best_threshold = 128

    for level in range(255):

        background_weight += histogram[level]

        background_sum += (
            level * histogram[level]
        )

        foreground_weight = (
            total_pixels - background_weight
        )

        if background_weight == 0:
            continue

        if foreground_weight == 0:
            break

        background_mean = (
            background_sum / background_weight
        )

        foreground_mean = (
            (total_intensity - background_sum)
            / foreground_weight
        )

        variance = (
            background_weight
            * foreground_weight
            * (background_mean - foreground_mean) ** 2
        )

        if variance > best_variance:

            best_variance = variance

            best_threshold = level + 1

    return int(best_threshold)


def otsu_threshold(
    image: Image.Image
) -> Image.Image:

    threshold = calculate_otsu_threshold(image)

    return fixed_threshold(
        image,
        threshold=threshold
    )