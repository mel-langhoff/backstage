from pathlib import Path

from PIL import Image

from night_school.dean.evaluator import StencilEvaluator
from night_school.dean.policy import QualityPolicy
from night_school.dean.exporter import ReportExporter


class StencilInspector:

    def __init__(
        self,
        evaluator: StencilEvaluator,
        policy: QualityPolicy
    ):
        self.evaluator = evaluator
        self.policy = policy
        self.exporter = ReportExporter()

    def inspect(
        self,
        stencil_path: Path,
        original_path: Path | None = None
    ) -> list[str]:

        stencil_path = Path(stencil_path)

        if original_path is not None:
            original_path = Path(original_path)

        with Image.open(stencil_path) as stencil:

            if original_path is not None:
                with Image.open(original_path) as original:
                    report = self.evaluator.evaluate(
                        stencil,
                        original
                    )
            else:
                report = self.evaluator.evaluate(stencil)

        warnings = self.policy.inspect(report)

        self.exporter.export(
            report,
            stencil_path.with_suffix(".json"),
            warnings=warnings,
            original=(
                original_path.name
                if original_path is not None
                else None
            ),
            stencil=stencil_path.name
        )

        return warnings