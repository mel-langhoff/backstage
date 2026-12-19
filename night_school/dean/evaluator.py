from PIL import Image

from night_school.dean.purity import calculate_purity
from night_school.dean.coverage import calculate_coverage
from night_school.dean.blank import is_blank
from night_school.dean.density import calculate_density
from night_school.dean.clarity import calculate_clarity
from night_school.dean.composition import calculate_utilization
from night_school.dean.likeness import LikenessEvaluator
from night_school.dean.report import QualityReport


class StencilEvaluator:

    def __init__(
        self,
        likeness_evaluator: LikenessEvaluator | None = None,
        purity_tolerance: int = 20
    ):
        self.likeness_evaluator = likeness_evaluator
        self.purity_tolerance = purity_tolerance

    def evaluate(
        self,
        stencil: Image.Image,
        original: Image.Image | None = None
    ) -> QualityReport:

        likeness = None

        if original is not None and self.likeness_evaluator is not None:
            likeness = self.likeness_evaluator.evaluate(
                original,
                stencil
            )

        return QualityReport(
            purity=calculate_purity(
                stencil,
                tolerance=self.purity_tolerance
            ),
            coverage=calculate_coverage(stencil),
            blank=is_blank(stencil),
            density=calculate_density(stencil),
            clarity=calculate_clarity(stencil),
            utilization=calculate_utilization(stencil),
            likeness=likeness
        )