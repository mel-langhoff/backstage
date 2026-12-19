import requests

from night_school.workflows.master import build_master_workflow


def main():
    workflow = build_master_workflow(
        image="biggie_canvas.png",
        reference="dylan_gray.png",
        lora="Stencil_Art_SD1.5.safetensors",

        positive=(
    "mad-stncl, "
    "(clean vector stencil portrait:1.4), "
    "(smooth flowing ink contours:1.4), "
    "young Biggie Smalls wearing a crown, "
    "full rounded cheeks, relaxed expression, "
    "accurate facial proportions, "
    "simplified facial contours, "
    "selective solid black shadow shapes, "
    "bold clothing silhouettes, "
    "defined gold chain rendered in black ink, "
    "economical linework, flat two-tone illustration, "
    "pure white background"
),
negative=(
    "(crosshatching:1.5), "
    "(wrinkles:1.4), "
    "(aged face:1.4), "
    "(sketchy overlapping lines:1.4), "
    "engraved texture, scratchy pen strokes, "
    "gradients, airbrush, metallic reflections, "
    "photographic shading, color, "
    "incomplete clothing, distorted anatomy, "
    "text, lettering, watermark, signature, "
    "fedora, statement earrings"
),

        style_weight=0.0,
        control_strength=0.55,
        denoise=0.55
    )

    print("Submitting master workflow...")

    response = requests.post(
        "http://127.0.0.1:8188/prompt",
        json={"prompt": workflow},
        timeout=30
    )

    print("Status:", response.status_code)
    print("Response:", response.text)


if __name__ == "__main__":
    main()