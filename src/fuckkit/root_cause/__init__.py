"""Root-cause evidence models, reasoning, and reporting for FUCK™.

The package contains the Sprint 9 foundation of immutable, validated models
for potential root-cause hypotheses, traceable evidence observations, and
explicit evidence-to-hypothesis relationships; the Sprint 10 deterministic
reasoning engine; and the Sprint 11 deterministic explanation and reporting
layer. The engine assesses and ranks supplied hypotheses using a transparent
unit evidence-balance heuristic, and the reporting layer turns those results
into immutable, evidence-traceable reports and explicit validated JSON. No
component claims probabilities or proof of causation.

The package uses only the Python standard library and the existing validation
helpers; importing it never requires the optional ML/anomaly dependencies.
"""

from __future__ import annotations

from .enums import EvidenceRole, EvidenceType, HypothesisStatus
from .errors import (
    DuplicateEvidenceReferenceError,
    DuplicateHypothesisError,
    InvalidEvidenceError,
    InvalidHypothesisError,
    InvalidReasoningInputError,
    InvalidReasoningResultError,
    InvalidReportError,
    ReportSerializationError,
    RootCauseError,
    RootCauseValidationError,
)
from .models import Evidence, HypothesisEvidence, RootCauseHypothesis
from .reasoning import RootCauseReasoner
from .reporting import RootCauseReporter
from .reports import (
    REPORT_LIMITATIONS,
    EvidenceTrace,
    HypothesisExplanation,
    RankingExplanation,
    ReportSummary,
    RootCauseReport,
)
from .results import (
    REASONING_METHODOLOGY,
    EvidenceContribution,
    HypothesisAssessment,
    HypothesisRanking,
    RankingStatus,
    ReasoningResult,
    ReasoningStatus,
)
from .serialization import (
    REPORT_SCHEMA,
    REPORT_SCHEMA_VERSION,
    report_from_dict,
    report_from_json,
    report_to_dict,
    report_to_json,
)

__all__ = [
    "DuplicateEvidenceReferenceError",
    "DuplicateHypothesisError",
    "Evidence",
    "EvidenceContribution",
    "EvidenceRole",
    "EvidenceTrace",
    "EvidenceType",
    "HypothesisAssessment",
    "HypothesisEvidence",
    "HypothesisExplanation",
    "HypothesisRanking",
    "HypothesisStatus",
    "InvalidEvidenceError",
    "InvalidHypothesisError",
    "InvalidReasoningInputError",
    "InvalidReasoningResultError",
    "InvalidReportError",
    "REASONING_METHODOLOGY",
    "REPORT_LIMITATIONS",
    "REPORT_SCHEMA",
    "REPORT_SCHEMA_VERSION",
    "RankingExplanation",
    "RankingStatus",
    "ReasoningResult",
    "ReasoningStatus",
    "ReportSerializationError",
    "ReportSummary",
    "RootCauseError",
    "RootCauseHypothesis",
    "RootCauseReasoner",
    "RootCauseReporter",
    "RootCauseReport",
    "RootCauseValidationError",
    "report_from_dict",
    "report_from_json",
    "report_to_dict",
    "report_to_json",
]
