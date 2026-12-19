from PIL import Image, ImageOps, ImageChops, ImageFilter

from face_map import INPUT_DIR, OUTPUT


LINEART_DIR = INPUT_DIR.parent / "output" / "night_school"


def main():
    print("Loading structural guides...")

    with Image.open(
        LINEART_DIR / "debug_lineart_00003_.png"
    ) as source:
        lineart = source.convert("L")

    with Image.open(OUTPUT / "face_guide.png") as source:
        face = source.convert("L")

    # Match the center crop used by ComfyUI.
    face = ImageOps.fit(
        face,
        lineart.size,
        method=Image.Resampling.LANCZOS,
        centering=(0.5, 0.5)
    )

    # Strengthen anatomical contours.
    face = face.filter(ImageFilter.MaxFilter(3))

    # Combine white lines from both images.
    combined = ImageChops.lighter(lineart, face)

    combined.convert("RGB").save(
        INPUT_DIR / "biggie_combined.png"
    )

    # Create a readable black-on-white preview.
    ImageOps.invert(combined).save(
        OUTPUT / "combined_preview.png"
    )

    print("Combined structural guide created.")
    print("Saved biggie_combined.png")
    print("Saved combined_preview.png")


if __name__ == "__main__":
    main()