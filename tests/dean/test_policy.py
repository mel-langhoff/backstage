from dataclasses import replace

import pytest

from night_school.dean.report import QualityReport
from night_school.dean.policy import QualityPolicy


@pytest.fixture
def report():
    return QualityReport(
        purity=95.0,
        coverage=25.0,
        blank=False,
        density=3.0,
        clarity=15.0,
        utilization=85.0,
        likeness=0.65
    )


@pytest.fixture
def policy():
    return QualityPolicy(
        min_purity=80.0,
        min_utilization=30.0,
        min_likeness=0.30
    )


def test_good_report_has_no_warnings(policy, report):
    assert policy.inspect(report) == []


def test_blank_image_warning(policy, report):
    report = replace(report, blank=True)

    assert "BLANK_IMAGE" in policy.inspect(report)


def test_low_purity_warning(policy, report):
    report = replace(report, purity=60.0)

    assert "LOW_PURITY" in policy.inspect(report)


def test_low_utilization_warning(policy, report):
    report = replace(report, utilization=10.0)

    assert "LOW_UTILIZATION" in policy.inspect(report)


def test_low_likeness_warning(policy, report):
    report = replace(report, likeness=0.15)

    assert "LOW_LIKENESS" in policy.inspect(report)


def test_missing_likeness_is_not_a_failure(policy, report):
    report = replace(report, likeness=None)

    assert "LOW_LIKENESS" not in policy.inspect(report)


def test_multiple_warnings(policy, report):
    report = replace(
        report,
        purity=50.0,
        utilization=10.0,
        likeness=0.10
    )

    assert set(policy.inspect(report)) == {
        "LOW_PURITY",
        "LOW_UTILIZATION",
        "LOW_LIKENESS"
    }


def test_thresholds_are_configurable(report):
    strict = QualityPolicy(min_purity=99.0)
    relaxed = QualityPolicy(min_purity=70.0)

    assert "LOW_PURITY" in strict.inspect(report)
    assert "LOW_PURITY" not in relaxed.inspect(report)


def test_exact_threshold_does_not_trigger_warning(
    policy, report
):
    report = replace(
        report,
        purity=80.0,
        utilization=30.0,
        likeness=0.30
    )

    assert policy.inspect(report) == []