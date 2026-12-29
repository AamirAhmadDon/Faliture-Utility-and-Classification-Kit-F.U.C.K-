"""Structured results for the unsupervised anomaly detector."""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import StrEnum
from typing import Final

from .config import AnomalyModelConfig

__all__ = [
    "DECISION_SCORE_THRESHOLD",
    "AnomalyResult",
    "AnomalyStatus",
]

DECISION_SCORE_THRESHOLD: Final[float] = 1.0
"""Jointly normalized decision boundary where anomaly_score equals 1.0."""


class AnomalyStatus(StrEnum):
    """Whether a description deviates from the learned reference profile."""

    NORMAL = "normal"
    ANOMALY = "anomaly"


def _validate_finite_number(value: object, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(
            f"{field_name} must be a number, got "
            f"{type(value).__name__}"
        )
    numeric = float(value)
    if not math.isfinite(numeric):
        raise ValueError(
            f"{field_name} must be a finite number, got {value!r}"
        )
    return numeric


@dataclass(frozen=True, slots=True)
class AnomalyResult:
    """Immutable result of scoring one failure description.

    ``anomaly_score`` is a dimensionless, model-relative deviation score
    normalized so that a description is flagged as an anomaly when its score
    is strictly greater than :data:`DECISION_SCORE_THRESHOLD` (``1.0``).
    Higher values mean greater deviation from the reference profile. The
    score is not a probability, severity, business impact, failure
    likelihood, or root-cause diagnosis.

    The score is the larger of two threshold-normalized components:

    * ``isolation_score / isolation_threshold`` from the fitted isolation
      forest over TF-IDF profile features, and
    * ``profile_novelty / novelty_threshold`` from the transparent TF-IDF
      profile-novelty boundary.

    The component thresholds are derived from one joint threshold calibrated
    on deterministic out-of-fold combined scores. Component values and derived
    thresholds are exposed for inspection and debugging.

    Attributes:
        original_description: Original description supplied by the caller.
        status: :class:`AnomalyStatus` derived from the decision threshold.
        anomaly_score: Normalized deviation score; higher means more unusual
            relative to the reference profile.
        score_threshold: Normalized decision boundary (always ``1.0``).
        config: Immutable detector configuration used to fit the model.
        reference_size: Effective token-distinct reference-description count
            used to fit.
        isolation_score: Raw isolation-forest deviation score; higher means
            more isolated.
        isolation_threshold: Jointly calibrated isolation-score boundary.
        profile_novelty: TF-IDF profile novelty in ``[0, 1]``; higher means
            the description is less supported by the reference profile.
        novelty_threshold: Jointly calibrated profile-novelty boundary.
    """

    original_description: str
    status: AnomalyStatus
    anomaly_score: float
    score_threshold: float
    config: AnomalyModelConfig
    reference_size: int
    isolation_score: float
    isolation_threshold: float
    profile_novelty: float
    novelty_threshold: float

    def __post_init__(self) -> None:
        if not isinstance(self.original_description, str):
            raise TypeError(
                "original_description must be a str, got "
                f"{type(self.original_description).__name__}"
            )
        if not isinstance(self.status, AnomalyStatus):
            raise TypeError(
                "status must be an AnomalyStatus, got "
                f"{type(self.status).__name__}"
            )
        score = _validate_finite_number(
            self.anomaly_score, "anomaly_score"
        )
        threshold = _validate_finite_number(
            self.score_threshold, "score_threshold"
        )
        if abs(threshold - DECISION_SCORE_THRESHOLD) > 1e-12:
            raise ValueError(
                "score_threshold must equal DECISION_SCORE_THRESHOLD "
                f"({DECISION_SCORE_THRESHOLD})"
            )
        object.__setattr__(self, "anomaly_score", score)
        object.__setattr__(self, "score_threshold", threshold)

        for field_name in (
            "isolation_score",
            "isolation_threshold",
            "profile_novelty",
            "novelty_threshold",
        ):
            numeric = _validate_finite_number(
                getattr(self, field_name), field_name
            )
            object.__setattr__(self, field_name, numeric)
        if self.isolation_threshold <= 0.0:
            raise ValueError("isolation_threshold must be positive")
        if self.novelty_threshold <= 0.0:
            raise ValueError("novelty_threshold must be positive")
        if not 0.0 <= self.profile_novelty <= 1.0:
            raise ValueError("profile_novelty must be between 0 and 1")

        if not isinstance(self.config, AnomalyModelConfig):
            raise TypeError(
                "config must be an AnomalyModelConfig, got "
                f"{type(self.config).__name__}"
            )
        if (
            isinstance(self.reference_size, bool)
            or not isinstance(self.reference_size, int)
            or self.reference_size <= 0
        ):
            raise ValueError("reference_size must be a positive int")

        expected_score = max(
            self.isolation_score / self.isolation_threshold,
            self.profile_novelty / self.novelty_threshold,
        )
        if abs(score - expected_score) > 1e-12:
            raise ValueError(
                "anomaly_score must equal max(isolation_score / "
                "isolation_threshold, profile_novelty / novelty_threshold)"
            )
        expected_status = (
            AnomalyStatus.ANOMALY
            if score > threshold
            else AnomalyStatus.NORMAL
        )
        if self.status is not expected_status:
            raise ValueError(
                "status is inconsistent with anomaly_score and "
                "score_threshold"
            )

    @property
    def is_anomaly(self) -> bool:
        """Whether the status is :attr:`AnomalyStatus.ANOMALY`."""
        return self.status is AnomalyStatus.ANOMALY

    @property
    def algorithm(self) -> str:
        """Identifier of the underlying anomaly detection approach."""
        return "tfidf_profile_isolation_forest"
