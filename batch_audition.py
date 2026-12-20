import argparse
import time
from pathlib import Path

import requests

from flux_audition import build_workflow, BASE_URL

from night_school.clients.outputs import extract_output_paths
from night_school.dean.encoder import ImageEncoder
from night_school.dean.likeness import LikenessEvaluator
from night_school.dean.evaluator import StencilEvaluator
from night_school.dean.policy import QualityPolicy
from night_school.dean.inspector import StencilInspector


ROOT = Path(__file__).resolve().parent

MODEL_DIR = ROOT / "models" / "dinov2-small"

COMFY_DIR = (
    ROOT.parent
    / "ComfyUI_windows_portable"
    / "ComfyUI"
)

INPUT_DIR = COMFY_DIR / "input/night_school"
OUTPUT_DIR = COMFY_DIR / "output"

EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}

GENERATION_TIMEOUT = 600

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


def create_inspector():

    encoder = ImageEncoder(MODEL_DIR)

    likeness = LikenessEvaluator(encoder)

    evaluator = StencilEvaluator(
        likeness_evaluator=likeness,
        purity_tolerance=20
    )

    return StencilInspector(
        evaluator=evaluator,
        policy=QualityPolicy()
    )


def generate(image: Path) -> list[Path]:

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

        elapsed = time.monotonic() - started

        if elapsed > GENERATION_TIMEOUT:
            raise TimeoutError(
                f"Generation exceeded {GENERATION_TIMEOUT} seconds."
            )

        response = requests.get(
            f"{BASE_URL}/history/{prompt_id}",
            timeout=30
        )

        response.raise_for_status()

        history = response.json()

        if prompt_id in history:

            result = history[prompt_id]
            status = result.get("status", {})

            if status.get("status_str") != "success":
                raise RuntimeError(status)

            paths = extract_output_paths(
                result.get("outputs", {}),
                OUTPUT_DIR
            )

            if not paths:
                raise RuntimeError(
                    "Generation completed without saved images."
                )

            print(
                f"GENERATION SUCCESS: "
                f"{image.name} ({elapsed:.1f}s)"
            )

            return paths

        time.sleep(5)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Maximum number of images to process."
    )

    args = parser.parse_args()

    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be at least 1")

    started = time.monotonic()

    print("\nNIGHT SCHOOL — AUTOMATED AUDITIONS")
    print("=" * 60)

    images = sorted(
        image
        for image in INPUT_DIR.iterdir()
        if image.is_file()
        and image.suffix.lower() in EXTENSIONS
    )

    if args.limit is not None:
        images = images[:args.limit]

    print(f"Photographs: {len(images)}")

    if not images:
        print("No photographs found.")
        return

    print("Summoning The Dean...")

    inspector = create_inspector()

    print("The Dean is ready.\n")

    generated = 0
    generation_failures = 0
    inspected = 0
    inspection_failures = 0
    clean = 0
    flagged = 0

    for index, image in enumerate(images, start=1):

        print(f"\n[{index}/{len(images)}] {image.name}")
        print("-" * 60)

        try:

            paths = generate(image)
            generated += len(paths)

        except Exception as error:

            generation_failures += 1

            print(f"GENERATION FAILED: {error}")

            continue

        for stencil_path in paths:

            try:

                print("The Dean is inspecting...")

                warnings = inspector.inspect(
                    stencil_path,
                    image
                )

                inspected += 1

                if warnings:

                    flagged += 1

                    print("STATUS: NEEDS REVIEW")

                    for warning in warnings:
                        print(f"  - {warning}")

                else:

                    clean += 1

                    print("STATUS: NO WARNINGS")

                print(
                    f"Report: "
                    f"{stencil_path.with_suffix('.json')}"
                )

            except Exception as error:

                inspection_failures += 1

                print(f"INSPECTION FAILED: {error}")

    elapsed = time.monotonic() - started

    print("\nNIGHT SCHOOL — SESSION COMPLETE")
    print("=" * 60)

    print(f"Generated stencils: {generated}")
    print(f"Generation failures: {generation_failures}")
    print(f"Inspected stencils: {inspected}")
    print(f"Inspection failures: {inspection_failures}")
    print(f"No warnings: {clean}")
    print(f"Needs review: {flagged}")
    print(f"Elapsed time: {elapsed:.2f} seconds")


if __name__ == "__main__":
    main()