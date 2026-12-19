from night_school.clients.comfy import ComfyClient
from night_school.workflows.stencil import build_workflow


def main():
    print("Night School: Biggie's audition begins.")

    client = ComfyClient()

    workflow = build_workflow(
        image="audition.jpg",
        lora="Stencil_Art_SD1.5.safetensors",
        positive=(
            "mad-stncl, monochrome, black and white, "
            "professional stencil portrait, bold solid shadows, "
            "clean contours, white background, negative space"
        ),
        negative=(
            "photorealistic, color, gradients, blurry, "
            "crosshatching, distorted face, cluttered background"
        )
    )

    print("Submitting assignment to ComfyUI...")

    result = client.post("prompt", {"prompt": workflow})

    print("Assignment submitted!")
    print(result)


if __name__ == "__main__":
    main()