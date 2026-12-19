from dataclasses import asdict

from night_school.dean.report import QualityReport


def test_report_stores_metrics():
    report = QualityReport(
        purity=92.22,
        coverage=28.02,
        blank=False,
        density=2.82,
        clarity=13.41,
        utilization=84.31,
        likeness=0.6203
    )

    assert report.purity == 92.22
    assert report.coverage == 28.02
    assert report.blank is False
    assert report.density == 2.82
    assert report.clarity == 13.41
    assert report.utilization == 84.31
    assert report.likeness == 0.6203


def test_likeness_is_optional():
    report = QualityReport(
        purity=90.0,
        coverage=25.0,
        blank=False,
        density=3.0,
        clarity=15.0,
        utilization=85.0
    )

    assert report.likeness is None


def test_report_can_be_converted_to_dictionary():
    report = QualityReport(
        purity=90.0,
        coverage=25.0,
        blank=False,
        density=3.0,
        clarity=15.0,
        utilization=85.0
    )

    result = asdict(report)

    assert isinstance(result, dict)
    assert result["purity"] == 90.0
    assert result["likeness"] is None
    assert len(result) == 7