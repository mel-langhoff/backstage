from PIL import Image

from night_school.dean.encoder import ImageEncoder
from night_school.dean.similarity import cosine_similarity


class LikenessEvaluator:

    def __init__(self, encoder: ImageEncoder):
        self.encoder = encoder

    def evaluate(
        self,
        original: Image.Image,
        stencil: Image.Image
    ) -> float:

        original_embedding = self.encoder.encode(original)
        stencil_embedding = self.encoder.encode(stencil)

        return cosine_similarity(
            original_embedding,
            stencil_embedding
        )