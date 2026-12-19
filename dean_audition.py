from pathlib import Path

from PIL import Image

from night_school.dean.purity import calculate_purity
from night_school.dean.coverage import calculate_coverage
from night_school.dean.blank import is_blank
from night_school.dean.density import calculate_density
from night_school.dean.clarity import calculate_clarity
from night_school.dean.composition import calculate_utilization


OUTPUT_DIR = (
    Path.home()
    / "Documents/coding_projects"
    / "ComfyUI_windows_portable/ComfyUI"
    / "output/night_school/batch"
)

EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp"}


def main():
    images = sorted(
        path
        for path in OUTPUT_DIR.rglob("*")
        if path.is_file()
        and path.suffix.lower() in EXTENSIONS
    )

    print("\nTHE DEAN — STENCIL EVALUATION")
    print("=" * 50)
    print(f"Found {len(images)} stencils.\n")

    for path in images:
        with Image.open(path) as image:
            purity = calculate_purity(image, tolerance=20)
            coverage = calculate_coverage(image)
            blank = is_blank(image)
            density = calculate_density(image)
            clarity = calculate_clarity(image)
            utilization = calculate_utilization(image)

        print(f"Subject: {path.parent.name}")
        print(f"File: {path.name}")
        print(f"Purity: {purity:.2f}%")
        print(f"Intermediate tones: {100 - purity:.2f}%")
        print(f"Foreground coverage: {coverage:.2f}%")
        print(f"Blank image: {'YES' if blank else 'NO'}")
        print(f"Detail density: {density:.2f}%")
        print(f"Edge clarity: {clarity:.2f}%")
        print(f"Canvas utilization: {utilization:.2f}%")
        print("-" * 50)


if __name__ == "__main__":
    main()