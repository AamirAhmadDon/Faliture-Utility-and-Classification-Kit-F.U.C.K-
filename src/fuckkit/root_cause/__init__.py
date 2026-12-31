"""Root-cause evidence models and deterministic reasoning for FUCK™.

The package contains the Sprint 9 foundation of immutable, validated models
for potential root-cause hypotheses, traceable evidence observations, and
explicit evidence-to-hypothesis relationships, plus the Sprint 10 deterministic
reasoning engine. The engine assesses and ranks supplied hypotheses using a
transparent unit evidence-balance heuristic, preserves evidence identifiers,
and explains its results without claiming probabilities or proof of causation.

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
    RootCauseError,
    RootCauseValidationError,
)
from .models import Evidence, HypothesisEvidence, RootCauseHypothesis
from .reasoning import RootCauseReasoner
from .results import (
    REASONING_METHODOLOGY,
    EvidenceContribution,
    HypothesisAssessment,
    HypothesisRanking,
    RankingStatus,
    ReasoningResult,
    ReasoningStatus,
)

__all__ = [
    "DuplicateEvidenceReferenceError",
    "DuplicateHypothesisError",
    "Evidence",
    "EvidenceContribution",
    "EvidenceRole",
    "EvidenceType",
    "HypothesisAssessment",
    "HypothesisEvidence",
    "HypothesisRanking",
    "HypothesisStatus",
    "InvalidEvidenceError",
    "InvalidHypothesisError",
    "InvalidReasoningInputError",
    "InvalidReasoningResultError",
    "REASONING_METHODOLOGY",
    "RankingStatus",
    "ReasoningResult",
    "ReasoningStatus",
    "RootCauseError",
    "RootCauseHypothesis",
    "RootCauseReasoner",
    "RootCauseValidationError",
]
