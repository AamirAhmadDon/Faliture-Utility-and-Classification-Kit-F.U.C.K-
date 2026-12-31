"""Domain enumerations for the root-cause analysis foundation."""

from __future__ import annotations

from enum import StrEnum

__all__ = [
    "EvidenceRole",
    "EvidenceType",
    "HypothesisStatus",
]


class EvidenceType(StrEnum):
    """Built-in kinds of evidence used to describe a failure observation.

    ``Evidence.evidence_type`` stores a stripped, non-empty string. The values
    below are recommended interoperable labels; callers may also supply a
    custom domain-specific type string. Matching is exact and case-sensitive
    after surrounding whitespace is stripped. ``OTHER`` is an explicit
    catch-all, and custom values are not silently treated as any built-in
    kind.
    """

    OBSERVATION = "observation"
    SYMPTOM = "symptom"
    LOG = "log"
    METRIC = "metric"
    ERROR_MESSAGE = "error_message"
    CONFIGURATION = "configuration"
    TRACE = "trace"
    TEST_RESULT = "test_result"
    OTHER = "other"


class EvidenceRole(StrEnum):
    """How one piece of evidence relates to a root-cause hypothesis.

    ``SUPPORTS`` asserts that the evidence is consistent with the hypothesis.
    ``CONTRADICTS`` asserts that the evidence is inconsistent with it.
    ``CONTEXTUAL`` is neutral background evidence that neither supports nor
    contradicts the hypothesis. A role is a caller-supplied evidence claim,
    not a computed probability or proof of causation.
    """

    SUPPORTS = "supports"
    CONTRADICTS = "contradicts"
    CONTEXTUAL = "contextual"


class HypothesisStatus(StrEnum):
    """Categorical assessment state of a root-cause hypothesis.

    Statuses describe the presence of directional evidence in the model; they
    are not probabilities, severity levels, or proof of causation:

    ``UNASSESSED``
        No assessment claim has been made. Evidence may already be linked, and
        no consistency rule is imposed on the evidence roles.
    ``SUPPORTED``
        At least one linked evidence item supports the hypothesis and none
        contradicts it. Supporting evidence does not confirm the hypothesis.
    ``CONTRADICTED``
        At least one linked evidence item contradicts the hypothesis and none
        supports it. This records conflicting evidence, not proof that the
        hypothesized cause is impossible.
    ``INSUFFICIENT_EVIDENCE``
        No linked evidence item supports or contradicts the hypothesis; only
        contextual evidence may be linked (or there may be no evidence yet).
    ``CONFLICTING_EVIDENCE``
        At least one linked evidence item supports and at least one contradicts
        the hypothesis. The conflict is represented explicitly and unresolved.

    ``CONFIRMED`` and ``REJECTED`` are deliberately not defined: this
    foundation has no proof or weighting calculus that could justify claiming a
    potential cause is proven or impossible. Numerical confidence is likewise
    not modelled here.
    """

    UNASSESSED = "unassessed"
    SUPPORTED = "supported"
    CONTRADICTED = "contradicted"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"
    CONFLICTING_EVIDENCE = "conflicting_evidence"
