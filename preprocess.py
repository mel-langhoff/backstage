from pathlib import Path
from PIL import Image, ImageOps, ImageEnhance


INPUT_DIR = (
    Path.home()
    / "Documents"
    / "coding_projects"
    / "ComfyUI_windows_portable"
    / "ComfyUI"
    / "input"
)


def grayscale(source, destination):
    image = Image.open(INPUT_DIR / source)
    image = ImageOps.grayscale(image)
    image.convert("RGB").save(INPUT_DIR / destination)

    print(f"Created {destination}")


def enhance_contours(source, destination):
    image = Image.open(INPUT_DIR / source)
    image = ImageOps.grayscale(image)

    # Brighten dark regions to reveal facial boundaries.
    image = image.point(
        lambda pixel: int(255 * (pixel / 255) ** 0.55)
    )

    # Sharpen facial contours.
    image = ImageEnhance.Sharpness(image).enhance(2.0)

    image.convert("RGB").save(INPUT_DIR / destination)

    print(f"Created {destination}")


def main():
    grayscale("audition.jpg", "biggie_gray.png")
    grayscale("dylan.png", "dylan_gray.png")

    enhance_contours(
        "audition.jpg",
        "biggie_enhanced.png"
    )

    print("Preprocessing complete.")


if __name__ == "__main__":
    main()