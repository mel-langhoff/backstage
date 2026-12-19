from night_school.clients.comfy import ComfyClient
from night_school.workflows.stencil import build_workflow


def main():
    print("Night School: Biggie's second audition.")

    client = ComfyClient()

    workflow = build_workflow(
        image="audition.jpg",
        lora="Stencil_Art_SD1.5.safetensors",
        denoise=.60,
        positive=(
            "mad-stncl, strictly two-tone black and white stencil, "
            "professional hand engraved glass portrait, "
            "pure white background, isolated subject, "
            "solid black shadows, deliberate variable line thickness, "
            "clean contours, recognizable facial features, "
            "minimal texture, elegant negative space"
        ),
        negative=(
            "color, red, yellow, gold, grayscale, gradients, "
            "crosshatching, halftone, photographic texture, "
            "background scenery, distorted anatomy, blurry"
        )
    )

    print("Submitting assignment to ComfyUI...")
    result = client.post("prompt", {"prompt": workflow})
    print("Assignment submitted!")
    print(result)


if __name__ == "__main__":
    main()