"""Tests for root-cause public API exposure and import isolation."""

from __future__ import annotations

import subprocess
import sys

import fuckkit
import fuckkit.root_cause as root_cause
from fuckkit import (
    DEFAULT_RULES,
    AnomalyDetector,
    DuplicateEvidenceReferenceError,
    Evidence,
    EvidenceRole,
    EvidenceType,
    HypothesisEvidence,
    HypothesisStatus,
    InvalidEvidenceError,
    InvalidHypothesisError,
    MLClassifier,
    RootCauseError,
    RootCauseHypothesis,
    RootCauseValidationError,
    RuleEngine,
    preprocess,
)

EXISTING_PUBLIC_NAMES = {
    "DEFAULT_RULES",
    "DEFAULT_STOPWORDS",
    "MAX_DESCRIPTION_LENGTH",
    "ClassificationResult",
    "ClassificationRule",
    "ClassificationStatus",
    "DescriptionTooLongError",
    "DescriptionValidationError",
    "EmptyDescriptionError",
    "FailureCategory",
    "FailureRecord",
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


def test_public_imports_expose_root_cause_api_and_preserve_existing() -> None:
    assert fuckkit.__version__ == "0.1.0"
    assert fuckkit.root_cause is root_cause
    assert len(fuckkit.__all__) == len(set(fuckkit.__all__))
    assert EXISTING_PUBLIC_NAMES <= set(fuckkit.__all__)
    assert len(root_cause.__all__) == len(set(root_cause.__all__))
    assert set(root_cause.__all__) <= set(fuckkit.__all__)

    for name in fuckkit.__all__:
        assert hasattr(fuckkit, name), f"missing top-level export: {name}"
    for name in root_cause.__all__:
        assert hasattr(root_cause, name), f"missing root_cause export: {name}"
        assert getattr(fuckkit, name) is getattr(root_cause, name)


def test_root_cause_error_hierarchy() -> None:
    assert issubclass(RootCauseError, Exception)
    assert issubclass(RootCauseValidationError, RootCauseError)
    assert issubclass(RootCauseValidationError, ValueError)
    assert issubclass(InvalidEvidenceError, RootCauseValidationError)
    assert issubclass(InvalidHypothesisError, RootCauseValidationError)
    assert issubclass(
        DuplicateEvidenceReferenceError, InvalidHypothesisError
    )
    assert issubclass(DuplicateEvidenceReferenceError, RootCauseError)


def test_importing_and_using_root_cause_does_not_import_sklearn() -> None:
    script = (
        "import sys\n"
        "import fuckkit\n"
        "import fuckkit.root_cause\n"
        "from fuckkit import (\n"
        "    Evidence, EvidenceRole, EvidenceType, HypothesisEvidence,\n"
        "    HypothesisStatus, RootCauseHypothesis,\n"
        ")\n"
        "evidence = Evidence(\n"
        "    evidence_id='ev-1',\n"
        "    evidence_type=EvidenceType.LOG,\n"
        "    content='Pump P-17 reported a seal leak.',\n"
        "    source='pump-controller.log',\n"
        ")\n"
        "hypothesis = RootCauseHypothesis(\n"
        "    hypothesis_id='hyp-1',\n"
        "    description='Cooling pump failure caused overheating',\n"
        "    status=HypothesisStatus.SUPPORTED,\n"
        "    evidence=(\n"
        "        HypothesisEvidence(\n"
        "            evidence=evidence, role=EvidenceRole.SUPPORTS\n"
        "        ),\n"
        "    ),\n"
        ")\n"
        "assert hypothesis.supporting_evidence == (evidence,)\n"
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


def test_existing_engines_still_import_and_construct_independently() -> None:
    result = RuleEngine(DEFAULT_RULES).evaluate(
        preprocess("Database connection refused")
    )
    assert result.category == "database_connectivity"
    assert result.matched_rule_id == "database-connection-refused"

    assert MLClassifier().pipeline is None
    assert AnomalyDetector().is_trained is False


def test_end_to_end_root_cause_model_example() -> None:
    evidence = Evidence(
        evidence_id="ev-log-1",
        evidence_type=EvidenceType.LOG,
        content="Pump P-17 reported a seal leak before shutdown.",
        source="pump-controller.log",
    )
    link = HypothesisEvidence(
        evidence=evidence, role=EvidenceRole.SUPPORTS
    )
    hypothesis = RootCauseHypothesis(
        hypothesis_id="hyp-pump-seal",
        description="Cooling pump seal leak caused the overheating",
        category="mechanical_failure",
        status=HypothesisStatus.SUPPORTED,
        evidence=(link,),
        rationale="Log excerpt reports the leak before shutdown.",
    )

    assert hypothesis.status is HypothesisStatus.SUPPORTED
    assert hypothesis.supporting_evidence == (evidence,)
    assert hypothesis.contradicting_evidence == ()
    assert hypothesis.contextual_evidence == ()
    assert hypothesis.evidence == (link,)
