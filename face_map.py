from pathlib import Path

import mediapipe as mp
import numpy as np
from PIL import Image, ImageDraw, ImageOps


ROOT = Path(__file__).resolve().parent

INPUT_DIR = (
    Path.home()
    / "Documents"
    / "coding_projects"
    / "ComfyUI_windows_portable"
    / "ComfyUI"
    / "input"
)

MODEL = ROOT / "models" / "face_landmarker.task"
OUTPUT = ROOT / "outputs"


def detect_face(image):
    options = mp.tasks.vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(
            model_asset_path=str(MODEL)
        ),
        running_mode=mp.tasks.vision.RunningMode.IMAGE,
        num_faces=1,
        min_face_detection_confidence=0.4
    )

    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=np.ascontiguousarray(image)
    )

    with mp.tasks.vision.FaceLandmarker.create_from_options(
        options
    ) as detector:
        result = detector.detect(mp_image)

    if not result.face_landmarks:
        raise RuntimeError("No face detected.")

    return result.face_landmarks[0]


def main():
    OUTPUT.mkdir(exist_ok=True)

    print("Loading Biggie...")

    with Image.open(INPUT_DIR / "audition.jpg") as source:
        image = ImageOps.exif_transpose(source).convert("RGB")

    print("Mapping facial anatomy...")

    landmarks = detect_face(image)

    width, height = image.size

    print(f"Detected {len(landmarks)} landmarks.")

    preview = image.copy()
    draw = ImageDraw.Draw(preview)

    radius = max(1, round(width / 500))

    for point in landmarks:
        x = round(point.x * width)
        y = round(point.y * height)

        draw.ellipse(
            (
                x - radius,
                y - radius,
                x + radius,
                y + radius
            ),
            fill="lime"
        )

    preview.save(OUTPUT / "biggie_landmarks.png")

    print("Facial mapping complete.")
    print("Saved outputs/biggie_landmarks.png")


if __name__ == "__main__":
    main()