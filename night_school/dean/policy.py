from dataclasses import dataclass

from night_school.dean.report import QualityReport


@dataclass(frozen=True)
class QualityPolicy:
    min_purity: float = 80.0
    min_utilization: float = 30.0
    min_likeness: float = 0.30

    def inspect(self, report: QualityReport) -> list[str]:
        warnings = []

        if report.blank:
            warnings.append("BLANK_IMAGE")

        if report.purity < self.min_purity:
            warnings.append("LOW_PURITY")

        if report.utilization < self.min_utilization:
            warnings.append("LOW_UTILIZATION")

        if report.likeness is not None:
            if report.likeness < self.min_likeness:
                warnings.append("LOW_LIKENESS")

        return warnings