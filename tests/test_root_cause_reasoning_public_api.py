"""Public API, compatibility, and regression tests for Sprint 10 reasoning."""

from __future__ import annotations

import subprocess
import sys

import pytest

import fuckkit
import fuckkit.root_cause as root_cause
from fuckkit import (
    DEFAULT_RULES,
    REASONING_METHODOLOGY,
    AnomalyDetector,
    DuplicateEvidenceReferenceError,
    DuplicateHypothesisError,
    Evidence,
    EvidenceContribution,
    EvidenceRole,
    EvidenceType,
    FailureRecord,
    HypothesisAssessment,
    HypothesisEvidence,
    HypothesisRanking,
    HypothesisStatus,
    InvalidEvidenceError,
    InvalidHypothesisError,
    InvalidReasoningInputError,
    InvalidReasoningResultError,
    MLClassifier,
    RankingStatus,
    ReasoningResult,
    ReasoningStatus,
    RootCauseError,
    RootCauseHypothesis,
    RootCauseReasoner,
    RootCauseValidationError,
    RuleEngine,
    preprocess,
    validate_description,
)
from fuckkit.cli import main as cli_main

SPRINT_9_ROOT_CAUSE_NAMES = {
    "DuplicateEvidenceReferenceError",
    "Evidence",
    "EvidenceRole",
    "EvidenceType",
    "HypothesisEvidence",
    "HypothesisStatus",
    "InvalidEvidenceError",
    "InvalidHypothesisError",
    "RootCauseError",
    "RootCauseHypothesis",
    "RootCauseValidationError",
}

SPRINT_10_ROOT_CAUSE_NAMES = {
    "DuplicateHypothesisError",
    "EvidenceContribution",
    "HypothesisAssessment",
    "HypothesisRanking",
    "InvalidReasoningInputError",
    "InvalidReasoningResultError",
    "REASONING_METHODOLOGY",
    "RankingStatus",
    "ReasoningResult",
    "ReasoningStatus",
    "RootCauseReasoner",
}

SPRINT_11_ROOT_CAUSE_NAMES = {
    "EvidenceTrace",
    "HypothesisExplanation",
    "InvalidReportError",
    "REPORT_LIMITATIONS",
    "REPORT_SCHEMA",
    "REPORT_SCHEMA_VERSION",
    "RankingExplanation",
    "ReportSerializationError",
    "ReportSummary",
    "RootCauseReport",
    "RootCauseReporter",
    "report_from_dict",
    "report_from_json",
    "report_to_dict",
    "report_to_json",
}

EXISTING_PUBLIC_NAMES = {
    "DEFAULT_ANOMALY_RANDOM_STATE",
    "DEFAULT_RANDOM_STATE",
    "DEFAULT_RULES",
    "DEFAULT_STOPWORDS",
    "MAX_DESCRIPTION_LENGTH",
    "AnomalyDetector",
    "AnomalyError",
    "ClassificationResult",
    "ClassificationRule",
    "ClassificationStatus",
    "DescriptionTooLongError",
    "DescriptionValidationError",
    "EmptyDescriptionError",
    "FailureCategory",
    "FailureRecord",
    "MLClassifier",
    "MLError",
    "NonAlphanumericDescriptionError",
    "PreprocessingResult",
    "RuleEngine",
    "RuleMatch",
    "__version__",
    "extract_keywords",
    "normalize_description",
    "preprocess",
    "tokenize",
    "validate_description",
}


def test_public_imports_expose_reasoning_api_and_preserve_existing() -> None:
    expected_root_cause_names = (
        SPRINT_9_ROOT_CAUSE_NAMES
        | SPRINT_10_ROOT_CAUSE_NAMES
        | SPRINT_11_ROOT_CAUSE_NAMES
    )

    assert fuckkit.__version__ == "0.1.0"
    assert fuckkit.root_cause is root_cause
    assert len(fuckkit.__all__) == len(set(fuckkit.__all__))
    assert EXISTING_PUBLIC_NAMES <= set(fuckkit.__all__)
    assert SPRINT_9_ROOT_CAUSE_NAMES <= set(fuckkit.__all__)
    assert SPRINT_10_ROOT_CAUSE_NAMES <= set(fuckkit.__all__)
    assert SPRINT_11_ROOT_CAUSE_NAMES <= set(fuckkit.__all__)
    assert set(root_cause.__all__) == expected_root_cause_names
    assert len(root_cause.__all__) == len(expected_root_cause_names)
    assert set(root_cause.__all__) <= set(fuckkit.__all__)

    for name in fuckkit.__all__:
        assert hasattr(fuckkit, name), f"missing top-level export: {name}"
    for name in root_cause.__all__:
        assert hasattr(root_cause, name), f"missing root_cause export: {name}"
        assert getattr(fuckkit, name) is getattr(root_cause, name)

    assert fuckkit.RootCauseReasoner is RootCauseReasoner
    assert fuckkit.ReasoningResult is ReasoningResult
    assert fuckkit.REASONING_METHODOLOGY is REASONING_METHODOLOGY


def test_root_cause_error_hierarchy_is_preserved_and_extended() -> None:
    assert issubclass(RootCauseError, Exception)
    assert issubclass(RootCauseValidationError, RootCauseError)
    assert issubclass(RootCauseValidationError, ValueError)
    assert issubclass(InvalidEvidenceError, RootCauseValidationError)
    assert issubclass(InvalidHypothesisError, RootCauseValidationError)
    assert issubclass(
        DuplicateEvidenceReferenceError, InvalidHypothesisError
    )
    assert issubclass(DuplicateEvidenceReferenceError, RootCauseError)

    for error_type in (
        InvalidReasoningInputError,
        InvalidReasoningResultError,
    ):
        assert issubclass(error_type, RootCauseValidationError)
        assert issubclass(error_type, RootCauseError)
        assert issubclass(error_type, ValueError)
    assert issubclass(
        DuplicateHypothesisError, InvalidReasoningInputError
    )
    assert issubclass(DuplicateHypothesisError, RootCauseError)
    assert issubclass(DuplicateHypothesisError, ValueError)


def test_importing_and_using_reasoning_does_not_import_sklearn() -> None:
    script = (
        "import sys\n"
        "import fuckkit\n"
        "import fuckkit.root_cause\n"
        "from fuckkit import (\n"
        "    Evidence, EvidenceRole, EvidenceType, HypothesisEvidence,\n"
        "    RankingStatus, RootCauseHypothesis, RootCauseReasoner,\n"
        ")\n"
        "evidence = Evidence(\n"
        "    evidence_id='ev-1',\n"
        "    evidence_type=EvidenceType.LOG,\n"
        "    content='Pump P-17 reported a seal leak.',\n"
        "    source='pump-controller.log',\n"
        ")\n"
        "first = RootCauseHypothesis(\n"
        "    hypothesis_id='hyp-1',\n"
        "    description='Cooling pump failure caused overheating',\n"
        "    evidence=(\n"
        "        HypothesisEvidence(\n"
        "            evidence=evidence, role=EvidenceRole.SUPPORTS\n"
        "        ),\n"
        "    ),\n"
        ")\n"
        "second = RootCauseHypothesis(\n"
        "    hypothesis_id='hyp-2',\n"
        "    description='Sensor failure caused overheating',\n"
        "    evidence=(\n"
        "        HypothesisEvidence(\n"
        "            evidence=evidence, role=EvidenceRole.SUPPORTS\n"
        "        ),\n"
        "    ),\n"
        ")\n"
        "result = RootCauseReasoner().evaluate((first, second))\n"
        "assert result.ranking_status is RankingStatus.TIED_LEADERS\n"
        "assert result.leader_ids == ('hyp-1', 'hyp-2')\n"
        "assert result.assessments[0].contributions[0].evidence is evidence\n"
        "assert 'sklearn' not in sys.modules\n"
        "assert 'numpy' not in sys.modules\n"
        "print('ok')\n"
    )
    completed = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    assert completed.stdout.strip() == "ok"


def test_sprint_1_to_9_behaviour_remains_intact() -> None:
    assert validate_description("  Database connection refused  ") == (
        "Database connection refused"
    )
    record = FailureRecord.from_description(
        "  Database connection refused after retries.  "
    )
    preprocessing = preprocess(record)
    assert preprocessing.validated_description == (
        "Database connection refused after retries."
    )
    assert preprocessing.tokens == (
        "Database",
        "connection",
        "refused",
        "after",
        "retries",
    )

    rule_result = RuleEngine(DEFAULT_RULES).evaluate(
        preprocess("Database connection refused")
    )
    assert rule_result.category == "database_connectivity"
    assert rule_result.matched_rule_id == "database-connection-refused"

    assert MLClassifier().pipeline is None
    assert AnomalyDetector().is_trained is False

    assert tuple(status.value for status in HypothesisStatus) == (
        "unassessed",
        "supported",
        "contradicted",
        "insufficient_evidence",
        "conflicting_evidence",
    )
    assert tuple(role.value for role in EvidenceRole) == (
        "supports",
        "contradicts",
        "contextual",
    )

    evidence = Evidence(
        evidence_id="ev-sprint9",
        evidence_type=EvidenceType.LOG,
        content="Original Sprint 9 observation.",
        source="test source",
    )
    link = HypothesisEvidence(
        evidence=evidence,
        role=EvidenceRole.SUPPORTS,
    )
    with pytest.raises(DuplicateEvidenceReferenceError):
        RootCauseHypothesis(
            hypothesis_id="hyp-duplicate",
            description="Duplicate evidence must still be rejected",
            evidence=(link, link),
        )
    with pytest.raises(InvalidHypothesisError):
        RootCauseHypothesis(
            hypothesis_id="hyp-inconsistent",
            description="Status must still match evidence",
            status=HypothesisStatus.SUPPORTED,
        )
    with pytest.raises(InvalidEvidenceError):
        Evidence(
            evidence_id="ev-empty",
            evidence_type=EvidenceType.LOG,
            content="   ",
            source="test",
        )


def test_placeholder_cli_behaviour_is_unchanged(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli_main() == 0
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err.strip() == (
        "The FUCK CLI is not implemented yet and is reserved for a future sprint."
    )


def test_end_to_end_competing_hypotheses_workflow() -> None:
    log = Evidence(
        evidence_id="ev-log-1",
        evidence_type=EvidenceType.LOG,
        content="Pump P-17 reported a seal leak before shutdown.",
        source="pump-controller.log",
    )
    pressure = Evidence(
        evidence_id="ev-pressure-1",
        evidence_type=EvidenceType.METRIC,
        content="Coolant pressure stayed normal at 4.2 bar.",
        source="sensor bus",
    )
    operator = Evidence(
        evidence_id="ev-operator-1",
        evidence_type=EvidenceType.OBSERVATION,
        content="Operator stated the coolant pump was still running.",
        source="operator report",
    )

    pump_seal = RootCauseHypothesis(
        hypothesis_id="hyp-pump-seal",
        description="Cooling pump seal leak caused overheating",
        category="mechanical_failure",
        status=HypothesisStatus.CONFLICTING_EVIDENCE,
        evidence=(
            HypothesisEvidence(log, EvidenceRole.SUPPORTS),
            HypothesisEvidence(pressure, EvidenceRole.CONTRADICTS),
        ),
    )
    sensor_fault = RootCauseHypothesis(
        hypothesis_id="hyp-sensor-fault",
        description="Temperature sensor drift caused the reported overheating",
        category="instrumentation",
        status=HypothesisStatus.UNASSESSED,
        evidence=(
            HypothesisEvidence(pressure, EvidenceRole.SUPPORTS),
            HypothesisEvidence(operator, EvidenceRole.SUPPORTS),
        ),
    )
    unknown = RootCauseHypothesis(
        hypothesis_id="hyp-unknown",
        description="An unidentified transient thermal event occurred",
        status=HypothesisStatus.INSUFFICIENT_EVIDENCE,
        evidence=(
            HypothesisEvidence(operator, EvidenceRole.CONTEXTUAL),
        ),
    )

    result = RootCauseReasoner().evaluate(
        (unknown, pump_seal, sensor_fault)
    )

    assert root_cause.RootCauseReasoner is RootCauseReasoner
    assert isinstance(result, ReasoningResult)
    assert result.hypothesis_count == 3
    assert tuple(
        assessment.hypothesis_id for assessment in result.assessments
    ) == ("hyp-pump-seal", "hyp-sensor-fault", "hyp-unknown")
    assert result.assessment_for("hyp-pump-seal").status is (
        ReasoningStatus.CONFLICTING_EVIDENCE
    )
    assert result.assessment_for("hyp-pump-seal").comparative_score == 0
    assert result.assessment_for("hyp-sensor-fault").status is (
        ReasoningStatus.SUPPORTED_BY_EVIDENCE
    )
    assert result.assessment_for("hyp-sensor-fault").comparative_score == 2
    assert result.assessment_for("hyp-unknown").status is (
        ReasoningStatus.INSUFFICIENT_EVIDENCE
    )
    assert result.assessment_for("hyp-unknown").comparative_score == 0

    assert result.ranking_status is RankingStatus.UNIQUE_LEADER
    assert result.leader_ids == ("hyp-sensor-fault",)
    assert result.leader is result.assessment_for("hyp-sensor-fault")
    assert tuple(
        (ranking.hypothesis_id, ranking.rank, ranking.tied)
        for ranking in result.rankings
    ) == (
        ("hyp-sensor-fault", 1, False),
        ("hyp-pump-seal", 2, True),
        ("hyp-unknown", 2, True),
    )

    pump_assessment = result.assessment_for("hyp-pump-seal")
    sensor_assessment = result.assessment_for("hyp-sensor-fault")
    assert pump_assessment.contributions[0].evidence is log
    assert pump_assessment.contributions[1].evidence is pressure
    assert pump_assessment.contributions[1].role is EvidenceRole.CONTRADICTS
    assert sensor_assessment.contributions[0].evidence is pressure
    assert sensor_assessment.contributions[0].role is EvidenceRole.SUPPORTS
    assert pump_seal.status is HypothesisStatus.CONFLICTING_EVIDENCE
    assert sensor_fault.status is HypothesisStatus.UNASSESSED
    assert unknown.status is HypothesisStatus.INSUFFICIENT_EVIDENCE
    assert "hyp-sensor-fault" in result.explanation
    assert "not a probability" in result.explanation
    assert "proof of causation" in result.explanation
    assert "conflict is unresolved" in pump_assessment.explanation
    assert "does not prove" in sensor_assessment.explanation
