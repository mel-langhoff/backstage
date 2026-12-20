from dataclasses import dataclass

from PIL import Image

from night_school.workshop.binarize import (
    fixed_threshold,
    otsu_threshold
)

from night_school.workshop.adaptive import (
    adaptive_threshold
)


@dataclass
class RefinementCandidate:

    name: str
    image: Image.Image


class CandidateGenerator:

    def generate(
        self,
        image: Image.Image
    ) -> list[RefinementCandidate]:

        candidates = []

        for threshold in [96, 128, 160]:

            candidates.append(
                RefinementCandidate(
                    name=f"fixed_{threshold}",
                    image=fixed_threshold(
                        image,
                        threshold=threshold
                    )
                )
            )

        candidates.append(
            RefinementCandidate(
                name="otsu",
                image=otsu_threshold(image)
            )
        )

        adaptive_presets = [
            ("adaptive_fine", 3, 5),
            ("adaptive_balanced", 7, 10),
            ("adaptive_broad", 15, 15)
        ]

        for name, radius, offset in adaptive_presets:

            candidates.append(
                RefinementCandidate(
                    name=name,
                    image=adaptive_threshold(
                        image,
                        radius=radius,
                        offset=offset
                    )
                )
            )

        return candidates