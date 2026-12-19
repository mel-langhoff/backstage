from PIL import Image, ImageDraw, ImageOps

from face_map import detect_face, INPUT_DIR, OUTPUT


JAW = [
    234, 93, 132, 58, 172, 136, 150,
    149, 176, 148, 152, 377, 400, 378,
    379, 365, 397, 288, 361, 323, 454
]

RIGHT_EYE = [
    33, 246, 161, 160, 159, 158, 157, 173,
    133, 155, 154, 153, 145, 144, 163, 7, 33
]

LEFT_EYE = [
    263, 466, 388, 387, 386, 385, 384, 398,
    362, 382, 381, 380, 374, 373, 390, 249, 263
]

RIGHT_BROW = [70, 63, 105, 66, 107]

LEFT_BROW = [336, 296, 334, 293, 300]

NOSE = [98, 97, 2, 326, 327]

LIPS = [
    61, 185, 40, 39, 37, 0, 267,
    269, 270, 409, 291, 375, 321,
    405, 314, 17, 84, 181, 91, 146, 61
]

MOUTH = [
    78, 191, 80, 81, 82, 13,
    312, 311, 310, 415, 308
]


def draw_contour(draw, landmarks, indices, size, color, thickness):
    width, height = size

    points = [
        (
            round(landmarks[i].x * width),
            round(landmarks[i].y * height)
        )
        for i in indices
    ]

    draw.line(
        points,
        fill=color,
        width=thickness,
        joint="curve"
    )


def main():
    OUTPUT.mkdir(exist_ok=True)

    with Image.open(INPUT_DIR / "audition.jpg") as source:
        image = ImageOps.exif_transpose(source).convert("RGB")

    print("Detecting facial anatomy...")

    landmarks = detect_face(image)

    preview = image.copy()
    guide = Image.new("RGB", image.size, "black")
    stencil = Image.new("RGB", image.size, "white")

    preview_draw = ImageDraw.Draw(preview)
    guide_draw = ImageDraw.Draw(guide)
    stencil_draw = ImageDraw.Draw(stencil)

    unit = max(1, round(image.width / 800))

    features = [
        (JAW, 3),
        (RIGHT_EYE, 2),
        (LEFT_EYE, 2),
        (RIGHT_BROW, 3),
        (LEFT_BROW, 3),
        (NOSE, 2),
        (LIPS, 2),
        (MOUTH, 2)
    ]

    for indices, thickness in features:
        for drawing, color in [
            (preview_draw, "lime"),
            (guide_draw, "white"),
            (stencil_draw, "black")
        ]:
            draw_contour(
                drawing,
                landmarks,
                indices,
                image.size,
                color,
                thickness * unit
            )

    preview.save(OUTPUT / "face_preview.png")
    guide.save(OUTPUT / "face_guide.png")
    stencil.save(OUTPUT / "face_stencil.png")

    print("Facial contour extraction complete.")
    print("Created face_preview.png")
    print("Created face_guide.png")
    print("Created face_stencil.png")


if __name__ == "__main__":
    main()