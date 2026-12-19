
import time
from pathlib import Path

import requests

from flux_audition import build_workflow, BASE_URL


INPUT_DIR = (
    Path.home()
    / "Documents/coding_projects"
    / "ComfyUI_windows_portable/ComfyUI"
    / "input/night_school"
)

EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}

PROMPT = (
    "Convert this photograph into a professional "
    "black-and-white stencil illustration for "
    "hand engraving on glass. Preserve the subject's "
    "identity, expression, anatomy and proportions. "
    "Use smooth, deliberate black contours, varied "
    "line thickness and selective solid black shadows. "
    "Simplify details into clean shapes. "
    "Remove all background scenery. "
    "Pure white background. "
    "Exactly two colors: black and white. "
    "No gradients, crosshatching or photographic shading."
)


def generate(image):
    workflow = build_workflow()

    workflow["54"]["inputs"]["image"] = (
        f"night_school/{image.name}"
    )

    workflow["4"]["inputs"]["text"] = PROMPT

    workflow["9"]["inputs"]["filename_prefix"] = (
        f"night_school/batch/{image.stem}/stencil"
    )

    started = time.monotonic()

    response = requests.post(
        f"{BASE_URL}/prompt",
        json={"prompt": workflow},
        timeout=30
    )

    response.raise_for_status()
    prompt_id = response.json()["prompt_id"]

    while True:
        response = requests.get(
            f"{BASE_URL}/history/{prompt_id}",
            timeout=30
        )

        response.raise_for_status()
        history = response.json()

        if prompt_id in history:
            result = history[prompt_id]
            status = result.get("status", {})
            elapsed = time.monotonic() - started

            if status.get("status_str") != "success":
                raise RuntimeError(status)

            print(f"SUCCESS: {image.name} ({elapsed:.1f}s)")
            return

        time.sleep(5)


def main():
    images = sorted(
        image for image in INPUT_DIR.iterdir()
        if image.is_file()
        and image.suffix.lower() in EXTENSIONS
    )

    print(f"Found {len(images)} photographs.")

    successful = 0
    failed = 0

    for index, image in enumerate(images, start=1):
        print(f"\n[{index}/{len(images)}] {image.name}")

        try:
            generate(image)
            successful += 1

        except Exception as error:
            print(f"FAILED: {image.name}: {error}")
            failed += 1

    print("\nBATCH COMPLETE")
    print(f"Successful: {successful}")
    print(f"Failed: {failed}")


if __name__ == "__main__":
    main()
