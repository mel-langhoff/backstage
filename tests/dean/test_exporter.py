import json

import pytest

from night_school.dean.report import QualityReport
from night_school.dean.exporter import ReportExporter


@pytest.fixture
def report():
    return QualityReport(
        purity=92.22,
        coverage=28.02,
        blank=False,
        density=2.82,
        clarity=13.41,
        utilization=84.31,
        likeness=0.6203
    )


def test_export_creates_json_file(tmp_path, report):
    destination = tmp_path / "report.json"

    exporter = ReportExporter()
    exporter.export(report, destination)

    assert destination.exists()


def test_export_preserves_metrics(tmp_path, report):
    destination = tmp_path / "report.json"

    ReportExporter().export(report, destination)

    data = json.loads(destination.read_text())

    assert data["metrics"]["purity"] == 92.22
    assert data["metrics"]["coverage"] == 28.02
    assert data["metrics"]["blank"] is False
    assert data["metrics"]["likeness"] == 0.6203


def test_export_preserves_warnings(tmp_path, report):
    destination = tmp_path / "report.json"

    ReportExporter().export(
        report,
        destination,
        warnings=["LOW_PURITY"]
    )

    data = json.loads(destination.read_text())

    assert data["warnings"] == ["LOW_PURITY"]


def test_export_preserves_source_information(tmp_path, report):
    destination = tmp_path / "report.json"

    ReportExporter().export(
        report,
        destination,
        original="bob dylan.jpg",
        stencil="stencil_00001_.png"
    )

    data = json.loads(destination.read_text())

    assert data["original"] == "bob dylan.jpg"
    assert data["stencil"] == "stencil_00001_.png"


def test_export_creates_parent_directories(tmp_path, report):
    destination = (
        tmp_path / "reports" / "dylan" / "report.json"
    )

    ReportExporter().export(report, destination)

    assert destination.exists()


def test_export_without_optional_information(tmp_path, report):
    destination = tmp_path / "report.json"

    ReportExporter().export(report, destination)

    data = json.loads(destination.read_text())

    assert data["warnings"] == []
    assert data["original"] is None
    assert data["stencil"] is None


def test_export_includes_schema_version(tmp_path, report):
    destination = tmp_path / "report.json"

    ReportExporter().export(report, destination)

    data = json.loads(destination.read_text())

    assert data["schema_version"] == 1