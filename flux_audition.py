
import json
import time
from pathlib import Path

import requests


BASE_URL = "http://127.0.0.1:8188"
ROOT = Path(__file__).resolve().parent


def build_workflow():
    with open(ROOT / "flux_workflow.json") as file:
        workflow = json.load(file)

    # Load Bananjo
    workflow["54"]["inputs"]["image"] = "audition.jpg"

    # Send our prompt directly to the text encoder
    workflow["4"]["inputs"]["text"] = (
        "Convert this photograph into a professional "
        "black-and-white stencil illustration for "
        "hand engraving on glass. Preserve the man's "
        "identity, expression, anatomy and crown. "
        "Use smooth, deliberate black contours, varied "
        "line thickness and selective solid black shadows. "
        "Simplify details into clean shapes. "
        "Pure white background. "
        "Exactly two colors: black and white. "
        "No gradients, crosshatching or photographic shading."
    )

    # Reduce generation workload
    workflow["17"]["inputs"]["resolution.megapixels"] = 0.4
    workflow["7"]["inputs"]["steps"] = 20
    workflow["7"]["inputs"]["seed"] = 42

    # Output location
    workflow["9"]["inputs"]["filename_prefix"] = (
        "night_school/flux/biggie_qc_001"
    )

    # Keep only the necessary generation nodes
    required_nodes = {
        "2", "3", "4", "7", "8",
        "9", "17", "54", "58", "59"
    }

    return {
        key: value
        for key, value in workflow.items()
        if key in required_nodes
    }


def main():
    workflow = build_workflow()

    print("Starting FLUX experiment...")
    print("Prompt enhancer: DISABLED")
    print("Sampling steps: 20")
    print("Resolution: 0.4 megapixels")

    started = time.monotonic()

    response = requests.post(
        f"{BASE_URL}/prompt",
        json={"prompt": workflow},
        timeout=30
    )

    print(response.text)
    response.raise_for_status()

    prompt_id = response.json()["prompt_id"]

    print(f"Job ID: {prompt_id}")

    while True:
        response = requests.get(
            f"{BASE_URL}/history/{prompt_id}",
            timeout=30
        )
        response.raise_for_status()

        history = response.json()
        elapsed = int(time.monotonic() - started)

        if prompt_id in history:
            result = history[prompt_id]
            status = result.get("status", {})

            print(f"\nFinished after {elapsed} seconds.")
            print("Status:", status.get("status_str"))
            print("Outputs:", result.get("outputs", {}))

            if status.get("status_str") != "success":
                print("Details:", status)
                raise SystemExit(1)

            break

        print(f"Waiting... {elapsed}s elapsed")
        time.sleep(10)


if __name__ == "__main__":
    main()
