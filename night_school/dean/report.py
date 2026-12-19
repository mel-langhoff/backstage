from dataclasses import dataclass


@dataclass(frozen=True)
class QualityReport:
    purity: float
    coverage: float
    blank: bool
    density: float
    clarity: float
    utilization: float
    likeness: float | None = None