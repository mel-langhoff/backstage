import requests

from night_school.workflows.stencil import build_workflow


def main():
    workflow = build_workflow(
        image="baby_banjo.jpg",
        lora="Stencil_Art_SD1.5.safetensors",
        positive=(
            "mad-stncl, "
            "(black and white stencil illustration:1.5), "
            "(clean bold contours:1.4), "
            "(solid black shadow shapes:1.4), "
            "dog wearing a banana costume, "
            "expressive dark eyes, long muzzle, "
            "accurate proportions, "
            "smooth flowing outlines, "
            "simplified fur, "
            "flat graphic illustration, "
            "pure white background"
        ),
        negative=(
            "color, yellow, brown, "
            "gradients, grayscale shading, "
            "crosshatching, photorealism, "
            "excessive fur detail, "
            "random scratches, blurry edges, "
            "distorted anatomy, scenery, text"
        ),
        strength=0.8,
        denoise=0.65,
        seed=42
    )

    workflow["3"]["inputs"]["strength_model"] = 0.0
    workflow["3"]["inputs"]["strength_clip"] = 0.0

    workflow["10"]["inputs"]["filename_prefix"] = (
        "night_school/banjo/experiment_002"
    )

    response = requests.post(
        "http://127.0.0.1:8188/prompt",
        json={"prompt": workflow},
        timeout=30
    )

    print(response.status_code)
    print(response.text)
    response.raise_for_status()


if __name__ == "__main__":
    main()