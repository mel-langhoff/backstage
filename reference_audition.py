import requests

from night_school.clients.comfy import ComfyClient
from night_school.workflows.reference import (
    build_reference_workflow
)


def main():
    client = ComfyClient()

    workflow = build_reference_workflow(
        image="audition.jpg",
        reference="dylan.png",
        lora="Stencil_Art_SD1.5.safetensors",
        positive=(
            "mad-stncl, black and white stencil portrait, "
            "bold solid shadows, clean contours, "
            "recognizable facial features, white background"
        ),
        negative=(
            "color, gradients, crosshatching, "
            "blurry, distorted face, excessive texture"
        ),
        style_weight=0.5,
        denoise=0.55
    )

    response = requests.post(
        "http://127.0.0.1:8188/prompt",
        json={"prompt": workflow},
        timeout=30
    )

    print("Status:", response.status_code)
    print("Response:", response.text)


if __name__ == "__main__":
    main()