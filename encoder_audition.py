from pathlib import Path

import torch
from transformers import AutoImageProcessor, AutoModel


MODEL_DIR = (
    Path(__file__).resolve().parent
    / "models"
    / "dinov2-small"
)


def main():
    print("THE DEAN — MODEL AUDITION")
    print("=" * 50)

    print(f"Model directory: {MODEL_DIR}")
    print(f"PyTorch version: {torch.__version__}")

    print("\nLoading image processor...")

    processor = AutoImageProcessor.from_pretrained(
        MODEL_DIR,
        local_files_only=True
    )

    print("Image processor loaded.")

    print("\nLoading DINOv2...")

    model = AutoModel.from_pretrained(
        MODEL_DIR,
        local_files_only=True
    )

    model = model.to("cpu")
    model.eval()

    print("Model loaded successfully.")
    print(f"Device: {next(model.parameters()).device}")
    print(f"Model type: {model.config.model_type}")
    print(f"Embedding size: {model.config.hidden_size}")

    print("\nTHE DEAN IS READY.")


if __name__ == "__main__":
    main()