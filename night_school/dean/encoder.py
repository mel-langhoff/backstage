from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModel


class ImageEncoder:

    def __init__(self, model_dir: Path):
        self.device = torch.device("cpu")

        self.processor = AutoImageProcessor.from_pretrained(
            model_dir,
            local_files_only=True
        )

        self.model = AutoModel.from_pretrained(
            model_dir,
            local_files_only=True
        )

        self.model = self.model.to(self.device)
        self.model.eval()

    def encode(self, image: Image.Image) -> np.ndarray:
        image = image.convert("RGB")

        inputs = self.processor(
            images=image,
            return_tensors="pt"
        )

        inputs = inputs.to(self.device)

        with torch.inference_mode():
            outputs = self.model(**inputs)

        embedding = outputs.last_hidden_state[0, 0]

        return embedding.cpu().numpy()