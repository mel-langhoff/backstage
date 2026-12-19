from pathlib import Path
import time

from PIL import Image

from night_school.dean.encoder import ImageEncoder
from night_school.dean.likeness import LikenessEvaluator
from night_school.dean.evaluator import StencilEvaluator
from night_school.dean.policy import QualityPolicy
from night_school.dean.exporter import ReportExporter


ROOT = Path(__file__).resolve().parent

MODEL_DIR = ROOT / "models" / "dinov2-small"

COMFY_DIR = (
    ROOT.parent
    / "ComfyUI_windows_portable"
    / "ComfyUI"
)

INPUT_DIR = COMFY_DIR / "input/night_school"
OUTPUT_DIR = COMFY_DIR / "output/night_school/batch"

EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp"}


def main():
    started = time.monotonic()

    print("\nTHE DEAN — OFFICE OF ACADEMIC AFFAIRS")
    print("=" * 60)

    print("Loading DINOv2...")

    encoder = ImageEncoder(MODEL_DIR)
    likeness = LikenessEvaluator(encoder)

    evaluator = StencilEvaluator(
        likeness_evaluator=likeness,
        purity_tolerance=20
    )

    policy = QualityPolicy()
    exporter = ReportExporter()

    originals = {
        path.stem: path
        for path in INPUT_DIR.iterdir()
        if path.is_file()
        and path.suffix.lower() in EXTENSIONS
    }

    stencils = sorted(
        path
        for path in OUTPUT_DIR.rglob("*")
        if path.is_file()
        and path.suffix.lower() in EXTENSIONS
    )

    print(f"Original photographs: {len(originals)}")
    print(f"Stencils awaiting evaluation: {len(stencils)}")
    print("=" * 60)

    evaluated = 0
    clean = 0
    flagged = 0
    failed = 0
    missing_originals = 0

    for path in stencils:
        subject = path.parent.name
        original_path = originals.get(subject)

        try:
            with Image.open(path) as stencil:

                if original_path is not None:
                    with Image.open(original_path) as original:
                        report = evaluator.evaluate(
                            stencil,
                            original
                        )
                else:
                    report = evaluator.evaluate(stencil)
                    missing_originals += 1

            warnings = policy.inspect(report)

            destination = path.with_suffix(".json")

            exporter.export(
                report,
                destination,
                warnings=warnings,
                original=(
                    original_path.name
                    if original_path is not None
                    else None
                ),
                stencil=path.name
            )

            evaluated += 1

            if warnings:
                flagged += 1
            else:
                clean += 1

            print(f"\nSubject: {subject}")
            print(f"Purity: {report.purity:.2f}%")
            print(f"Coverage: {report.coverage:.2f}%")
            print(f"Blank: {report.blank}")
            print(f"Density: {report.density:.2f}%")
            print(f"Clarity: {report.clarity:.2f}%")
            print(f"Utilization: {report.utilization:.2f}%")

            if report.likeness is not None:
                print(f"Likeness: {report.likeness:.4f}")
            else:
                print("Likeness: NOT EVALUATED")

            if warnings:
                print("Status: NEEDS REVIEW")

                for warning in warnings:
                    print(f"  - {warning}")
            else:
                print("Status: NO WARNINGS")

            print(f"Report saved: {destination.name}")

        except Exception as error:
            failed += 1
            print(f"\nFAILED: {subject}")
            print(f"Error: {error}")

        print("-" * 60)

    elapsed = time.monotonic() - started

    print("\nACADEMIC EVALUATION COMPLETE")
    print("=" * 60)
    print(f"Total submissions: {len(stencils)}")
    print(f"Evaluated: {evaluated}")
    print(f"No warnings: {clean}")
    print(f"Needs review: {flagged}")
    print(f"Missing originals: {missing_originals}")
    print(f"Failed evaluations: {failed}")
    print(f"Elapsed time: {elapsed:.2f} seconds")


if __name__ == "__main__":
    main()