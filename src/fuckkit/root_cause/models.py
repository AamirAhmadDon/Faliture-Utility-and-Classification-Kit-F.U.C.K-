"""Immutable, validated root-cause hypothesis and evidence models.

This module provides the Sprint 9 foundation for representing potential
causes, traceable evidence, and explicit evidence-to-hypothesis relationships.
It performs no automated assessment, scoring, or ranking: a hypothesis is
merely a structured candidate cause, and its status records only the presence
of directional evidence (or the absence of an assessment).
"""

from __future__ import annotations

from dataclasses import dataclass

from .enums import EvidenceRole, EvidenceType, HypothesisStatus
from .errors import (
    DuplicateEvidenceReferenceError,
    InvalidEvidenceError,
    InvalidHypothesisError,
)
from .validation import (
    require_evidence_content,
    require_optional_text,
    require_text,
)

__all__ = [
    "Evidence",
    "HypothesisEvidence",
    "RootCauseHypothesis",
]


def _normalize_evidence_type(value: object) -> str:
    """Return a stripped non-empty evidence type string."""
    if isinstance(value, EvidenceType):
        return value.value
    if not isinstance(value, str):
        raise TypeError(
            "evidence_type must be a str or EvidenceType, got "
            f"{type(value).__name__}"
        )
    stripped = value.strip()
    if not stripped:
        raise InvalidEvidenceError("evidence_type must not be empty")
    return stripped


@dataclass(frozen=True, slots=True)
class Evidence:
    """Immutable, independently traceable evidence observation.

    Evidence records one observed fact and its provenance. It is separate from
    the hypothesis it may relate to: the relationship and its role are
    represented by :class:`HypothesisEvidence`. Text fields have surrounding
    whitespace stripped. Evidence content follows the existing description
    validation rules and preserves internal whitespace and line breaks.

    Attributes:
        evidence_id: Non-empty identifier for this evidence record. Identity is
            compared with exact case-sensitive string equality.
        evidence_type: Non-empty kind of evidence. Use a value from
            :class:`EvidenceType` or a custom domain-specific type string;
            matching is exact and case-sensitive after trimming.
        content: Validated observation content, such as a symptom, log excerpt,
            metric reading, or configuration statement. It is not interpreted
            or fabricated by this model.
        source: Non-empty provenance describing where the evidence came from
            (for example a log name, operator report, or test run).
    """

    evidence_id: str
    evidence_type: str
    content: str
    source: str

    def __post_init__(self) -> None:
        evidence_id = require_text(
            self.evidence_id, "evidence_id", InvalidEvidenceError
        )
        evidence_type = _normalize_evidence_type(self.evidence_type)
        content = require_evidence_content(self.content)
        source = require_text(self.source, "source", InvalidEvidenceError)

        object.__setattr__(self, "evidence_id", evidence_id)
        object.__setattr__(self, "evidence_type", evidence_type)
        object.__setattr__(self, "content", content)
        object.__setattr__(self, "source", source)


@dataclass(frozen=True, slots=True)
class HypothesisEvidence:
    """Immutable association between evidence and a hypothesis.

    The association carries the directional meaning of the relationship while
    keeping the underlying :class:`Evidence` independently reusable and
    traceable.

    Attributes:
        evidence: The independently represented evidence record.
        role: Whether the evidence supports, contradicts, or provides context
            for the associated hypothesis.
    """

    evidence: Evidence
    role: EvidenceRole

    def __post_init__(self) -> None:
        if not isinstance(self.evidence, Evidence):
            raise TypeError(
                "evidence must be an Evidence instance, got "
                f"{type(self.evidence).__name__}"
            )
        if not isinstance(self.role, EvidenceRole):
            raise TypeError(
                "role must be an EvidenceRole, got "
                f"{type(self.role).__name__}"
            )

    @property
    def evidence_id(self) -> str:
        """Identifier of the associated evidence record."""
        return self.evidence.evidence_id


@dataclass(frozen=True, slots=True)
class RootCauseHypothesis:
    """Immutable, validated candidate root cause with associated evidence.

    A hypothesis is a *potential* cause, not a confirmed diagnosis. It records
    identity, a human-readable description, an optional free-form category,
    its categorical assessment status, linked evidence associations, and an
    optional caller-supplied rationale. It contains no numerical confidence:
    Sprint 9 provides no assessment methodology that could justify one.

    The ``evidence`` tuple preserves caller order and must not reference the
    same ``evidence_id`` more than once. When ``status`` is not
    :attr:`HypothesisStatus.UNASSESSED`, it must agree with the linked
    evidence roles:

    * ``SUPPORTED`` requires at least one supporting and no contradicting
      evidence item.
    * ``CONTRADICTED`` requires at least one contradicting and no supporting
      evidence item.
    * ``INSUFFICIENT_EVIDENCE`` requires no supporting or contradicting
      evidence (contextual evidence only, or none).
    * ``CONFLICTING_EVIDENCE`` requires at least one supporting and at least
      one contradicting evidence item.

    Supporting ``SUPPORTED`` or ``CONTRADICTED`` is not confirmation or proof;
    see :class:`HypothesisStatus`.

    Attributes:
        hypothesis_id: Non-empty identifier for this hypothesis. Identity is
            compared with exact case-sensitive string equality.
        description: Non-empty human-readable statement of the potential cause.
        category: Optional non-empty free-form cause category. It is not
            restricted to :class:`fuckkit.FailureCategory`; ``None`` means no
            category was supplied.
        status: Categorical assessment status; defaults to ``UNASSESSED``.
        evidence: Tuple of :class:`HypothesisEvidence` associations in caller
            order. Duplicate evidence identifiers are rejected.
        rationale: Optional non-empty caller-supplied explanation or rationale.
            It is recorded, not generated.
    """

    hypothesis_id: str
    description: str
    category: str | None = None
    status: HypothesisStatus = HypothesisStatus.UNASSESSED
    evidence: tuple[HypothesisEvidence, ...] = ()
    rationale: str | None = None

    def __post_init__(self) -> None:
        hypothesis_id = require_text(
            self.hypothesis_id, "hypothesis_id", InvalidHypothesisError
        )
        description = require_text(
            self.description, "description", InvalidHypothesisError
        )
        category = require_optional_text(
            self.category, "category", InvalidHypothesisError
        )
        rationale = require_optional_text(
            self.rationale, "rationale", InvalidHypothesisError
        )

        if not isinstance(self.status, HypothesisStatus):
            raise TypeError(
                "status must be a HypothesisStatus, got "
                f"{type(self.status).__name__}"
            )
        if not isinstance(self.evidence, tuple) or not all(
            isinstance(link, HypothesisEvidence)
            for link in self.evidence
        ):
            raise TypeError(
                "evidence must be a tuple of HypothesisEvidence instances"
            )

        seen_ids: set[str] = set()
        for link in self.evidence:
            if link.evidence_id in seen_ids:
                raise DuplicateEvidenceReferenceError(
                    f"hypothesis {hypothesis_id!r} references evidence "
                    f"{link.evidence_id!r} more than once"
                )
            seen_ids.add(link.evidence_id)

        support_count = sum(
            1
            for link in self.evidence
            if link.role is EvidenceRole.SUPPORTS
        )
        contradict_count = sum(
            1
            for link in self.evidence
            if link.role is EvidenceRole.CONTRADICTS
        )

        if self.status is not HypothesisStatus.UNASSESSED:
            if support_count and contradict_count:
                expected = HypothesisStatus.CONFLICTING_EVIDENCE
            elif support_count:
                expected = HypothesisStatus.SUPPORTED
            elif contradict_count:
                expected = HypothesisStatus.CONTRADICTED
            else:
                expected = HypothesisStatus.INSUFFICIENT_EVIDENCE

            if self.status is not expected:
                raise InvalidHypothesisError(
                    f"status {self.status.value!r} is inconsistent with "
                    f"linked evidence ({support_count} supporting, "
                    f"{contradict_count} contradicting); expected "
                    f"{expected.value!r} or 'unassessed'"
                )

        object.__setattr__(self, "hypothesis_id", hypothesis_id)
        object.__setattr__(self, "description", description)
        object.__setattr__(self, "category", category)
        object.__setattr__(self, "rationale", rationale)

    @property
    def supporting_evidence(self) -> tuple[Evidence, ...]:
        """Evidence linked with role ``SUPPORTS``, in tuple order."""
        return tuple(
            link.evidence
            for link in self.evidence
            if link.role is EvidenceRole.SUPPORTS
        )

    @property
    def contradicting_evidence(self) -> tuple[Evidence, ...]:
        """Evidence linked with role ``CONTRADICTS``, in tuple order."""
        return tuple(
            link.evidence
            for link in self.evidence
            if link.role is EvidenceRole.CONTRADICTS
        )

    @property
    def contextual_evidence(self) -> tuple[Evidence, ...]:
        """Neutral/contextual evidence linked with role ``CONTEXTUAL``."""
        return tuple(
            link.evidence
            for link in self.evidence
            if link.role is EvidenceRole.CONTEXTUAL
        )
