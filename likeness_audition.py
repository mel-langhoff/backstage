from pathlib import Path
import time

from PIL import Image

from night_school.dean.encoder import ImageEncoder
from night_school.dean.similarity import cosine_similarity


ROOT = Path(__file__).resolve().parent

MODEL_DIR = ROOT / "models" / "dinov2-small"

COMFY_DIR = (
    ROOT.parent
    / "ComfyUI_windows_portable"
    / "ComfyUI"
)

INPUT_DIR = COMFY_DIR / "input/night_school"
OUTPUT_DIR = COMFY_DIR / "output/night_school/batch"

EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


def main():
    started = time.monotonic()

    print("\nTHE DEAN — LIKENESS AUDITION")
    print("=" * 60)

    print("Loading DINOv2...")
    encoder = ImageEncoder(MODEL_DIR)
    print("Model ready.\n")

    originals = sorted(
        path
        for path in INPUT_DIR.iterdir()
        if path.is_file()
        and path.suffix.lower() in EXTENSIONS
    )

    original_embeddings = {}

    print("Encoding original photographs...")

    for path in originals:
        with Image.open(path) as image:
            original_embeddings[path.stem] = encoder.encode(image)

        print(f"Encoded: {path.name}")

    stencils = sorted(
        path
        for path in OUTPUT_DIR.rglob("*")
        if path.is_file()
        and path.suffix.lower() in EXTENSIONS
    )

    print(f"\nFound {len(stencils)} stencils.\n")

    evaluated = 0
    correct_matches = 0
    skipped = 0

    for path in stencils:
        subject = path.parent.name

        if subject not in original_embeddings:
            print(f"SKIPPED: {subject} — original not found")
            skipped += 1
            continue

        with Image.open(path) as image:
            stencil_embedding = encoder.encode(image)

        scores = {
            name: cosine_similarity(
                embedding,
                stencil_embedding
            )
            for name, embedding in original_embeddings.items()
        }

        matched_score = scores[subject]

        best_match = max(scores, key=scores.get)

        mismatches = {
            name: score
            for name, score in scores.items()
            if name != subject
        }

        correct = best_match == subject

        evaluated += 1

        if correct:
            correct_matches += 1

        print(f"Subject: {subject}")
        print(f"File: {path.name}")
        print(f"Matched similarity: {matched_score:.4f}")

        if mismatches:
            hardest_mismatch = max(
                mismatches,
                key=mismatches.get
            )

            mismatch_score = mismatches[hardest_mismatch]
            margin = matched_score - mismatch_score

            print(f"Closest unrelated: {hardest_mismatch}")
            print(f"Mismatched similarity: {mismatch_score:.4f}")
            print(f"Similarity margin: {margin:+.4f}")

        print(f"Best match: {best_match}")
        print(f"Correct match: {'YES' if correct else 'NO'}")
        print("-" * 60)

    elapsed = time.monotonic() - started

    print("\nAUDITION COMPLETE")
    print(f"Evaluated: {evaluated}")
    print(f"Skipped: {skipped}")
    print(f"Correct matches: {correct_matches}/{evaluated}")

    if evaluated:
        accuracy = correct_matches / evaluated * 100
        print(f"Retrieval accuracy: {accuracy:.2f}%")

    print(f"Elapsed time: {elapsed:.1f} seconds")


if __name__ == "__main__":
    main()