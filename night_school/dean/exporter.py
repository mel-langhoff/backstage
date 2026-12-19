import json

from dataclasses import asdict
from pathlib import Path

from night_school.dean.report import QualityReport


class ReportExporter:

    def export(
        self,
        report: QualityReport,
        destination: Path,
        warnings: list[str] | None = None,
        original: str | None = None,
        stencil: str | None = None
    ) -> Path:

        destination = Path(destination)

        data = {
            "schema_version": 1,
            "original": original,
            "stencil": stencil,
            "metrics": asdict(report),
            "warnings": warnings if warnings is not None else []
        }

        destination.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        destination.write_text(
            json.dumps(data, indent=4, allow_nan=False),
            encoding="utf-8"
        )

        return destination