"""Immutable, validated results for the root-cause reasoning engine.

The result models in this module are separate from the Sprint 9 hypothesis
and evidence models. They record deterministic, traceable, comparative
assessments of supplied hypotheses; they never turn evidence into proof of
causation.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from enum import StrEnum
from typing import Final

from .enums import EvidenceRole
from .errors import InvalidReasoningResultError
from .models import Evidence, RootCauseHypothesis
from .validation import require_text

__all__ = [
    "REASONING_METHODOLOGY",
    "EvidenceContribution",
    "HypothesisAssessment",
    "HypothesisRanking",
    "RankingStatus",
    "ReasoningResult",
    "ReasoningStatus",
]

REASONING_METHODOLOGY: Final[str] = "unit_evidence_balance_v1"
"""Identifier of the fixed comparative methodology used by the engine."""

_CONTRIBUTION_BY_ROLE: Final[dict[EvidenceRole, int]] = {
    EvidenceRole.SUPPORTS: 1,
    EvidenceRole.CONTRADICTS: -1,
    EvidenceRole.CONTEXTUAL: 0,
}


class ReasoningStatus(StrEnum):
    """Categorical evidence assessment produced by the reasoning engine.

    These statuses describe how the *supplied* evidence roles relate to a
    hypothesis under the unit evidence-balance methodology. They are a separate
    enumeration from Sprint 9's :class:`HypothesisStatus` and are not
    probabilities, confidence levels, or proof of causation:

    ``SUPPORTED_BY_EVIDENCE``
        At least one supporting association and no contradicting association.
        Supporting evidence does not establish that the hypothesis is true.
    ``CONTRADICTED_BY_EVIDENCE``
        At least one contradicting association and no supporting association.
        Contradicting evidence does not prove the hypothesis impossible.
    ``INSUFFICIENT_EVIDENCE``
        No supporting or contradicting associations; contextual evidence may be
        present but is excluded from directional assessment.
    ``CONFLICTING_EVIDENCE``
        At least one supporting and at least one contradicting association.
        The conflict is represented explicitly and remains unresolved.

    ``UNASSESSED``, ``CONFIRMED``, ``PROVEN``, and ``REJECTED`` are
    deliberately absent.
    """

    SUPPORTED_BY_EVIDENCE = "supported_by_evidence"
    CONTRADICTED_BY_EVIDENCE = "contradicted_by_evidence"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"
    CONFLICTING_EVIDENCE = "conflicting_evidence"


class RankingStatus(StrEnum):
    """Top-level outcome of comparing the supplied hypotheses.

    ``UNIQUE_LEADER`` and ``TIED_LEADERS`` describe only the comparative
    ordering of the supplied set, not proof or real-world likelihood.
    """

    NO_HYPOTHESES = "no_hypotheses"
    UNIQUE_LEADER = "unique_leader"
    TIED_LEADERS = "tied_leaders"


def _require_int(value: object, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(
            f"{field_name} must be an int, got {type(value).__name__}"
        )
    return value


def _format_score(score: int) -> str:
    return f"{score:+d}" if score else "0"


def _format_ids(identifiers: tuple[str, ...]) -> str:
    if not identifiers:
        return "none"
    return ", ".join(repr(identifier) for identifier in identifiers)


def _contribution_for_role(role: EvidenceRole) -> int:
    """Return the fixed unit contribution for one evidence role."""
    return _CONTRIBUTION_BY_ROLE[role]


def _status_for_counts(
    support_count: int, contradict_count: int
) -> ReasoningStatus:
    """Derive a reasoning status from directional evidence counts."""
    if support_count and contradict_count:
        return ReasoningStatus.CONFLICTING_EVIDENCE
    if support_count:
        return ReasoningStatus.SUPPORTED_BY_EVIDENCE
    if contradict_count:
        return ReasoningStatus.CONTRADICTED_BY_EVIDENCE
    return ReasoningStatus.INSUFFICIENT_EVIDENCE


@dataclass(frozen=True, slots=True)
class EvidenceContribution:
    """Immutable contribution of one evidence association to one hypothesis.

    Every association contributes one equal unit according to its role:
    ``SUPPORTS`` gives ``+1``, ``CONTRADICTS`` gives ``-1``, and
    ``CONTEXTUAL`` gives ``0``. Evidence content, source, type, and any caller
    rationale never change the contribution.

    Attributes:
        hypothesis_id: Identifier of the assessed hypothesis.
        evidence: Original immutable :class:`Evidence` record.
        role: Association role supplied through Sprint 9's model.
        position: Zero-based position of the association in the hypothesis's
            original evidence tuple.
        contribution: Fixed unit value ``+1``, ``-1``, or ``0`` matching
            ``role``.
    """

    hypothesis_id: str
    evidence: Evidence
    role: EvidenceRole
    position: int
    contribution: int

    def __post_init__(self) -> None:
        hypothesis_id = require_text(
            self.hypothesis_id,
            "hypothesis_id",
            InvalidReasoningResultError,
        )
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
        position = _require_int(self.position, "position")
        if position < 0:
            raise InvalidReasoningResultError(
                "position must be non-negative"
            )
        contribution = _require_int(self.contribution, "contribution")
        expected = _contribution_for_role(self.role)
        if contribution != expected:
            raise InvalidReasoningResultError(
                f"contribution for role {self.role.value!r} must be "
                f"{expected}, got {contribution}"
            )

        object.__setattr__(self, "hypothesis_id", hypothesis_id)
        object.__setattr__(self, "position", position)

    @property
    def evidence_id(self) -> str:
        """Identifier of the associated evidence record."""
        return self.evidence.evidence_id

    @property
    def evidence_type(self) -> str:
        """Evidence type string preserved from the associated evidence."""
        return self.evidence.evidence_type

    @property
    def explanation(self) -> str:
        """Deterministically explain this single evidence contribution."""
        if self.role is EvidenceRole.SUPPORTS:
            action = f"supports hypothesis {self.hypothesis_id!r}"
        elif self.role is EvidenceRole.CONTRADICTS:
            action = f"contradicts hypothesis {self.hypothesis_id!r}"
        else:
            action = f"is contextual for hypothesis {self.hypothesis_id!r}"
        sentence = (
            f"Evidence {self.evidence_id!r} "
            f"(type {self.evidence_type!r}) {action} with contribution "
            f"{_format_score(self.contribution)} at position {self.position}."
        )
        if self.role is EvidenceRole.CONTEXTUAL:
            sentence += (
                " Contextual evidence is excluded from the comparative score."
            )
        return sentence


@dataclass(frozen=True, slots=True)
class HypothesisAssessment:
    """Immutable assessment of one Sprint 9 hypothesis.

    ``comparative_score`` is the supporting association count minus the
    contradicting association count. It is an integer comparative heuristic,
    not a probability, confidence value, or causal proof. Contextual evidence
    is retained and traceable but contributes zero.

    The stored contributions must correspond one-to-one, in original order, to
    ``hypothesis.evidence``. The status and score are re-derived and validated
    against those contributions.

    Attributes:
        hypothesis: Original immutable Sprint 9 hypothesis that was assessed.
        status: Explicit reasoning status derived from directional evidence.
        contributions: Evidence-level contributions in original association
            order.
        comparative_score: Supporting count minus contradicting count.
    """

    hypothesis: RootCauseHypothesis
    status: ReasoningStatus
    contributions: tuple[EvidenceContribution, ...]
    comparative_score: int

    def __post_init__(self) -> None:
        if not isinstance(self.hypothesis, RootCauseHypothesis):
            raise TypeError(
                "hypothesis must be a RootCauseHypothesis, got "
                f"{type(self.hypothesis).__name__}"
            )
        if not isinstance(self.status, ReasoningStatus):
            raise TypeError(
                "status must be a ReasoningStatus, got "
                f"{type(self.status).__name__}"
            )
        if not isinstance(self.contributions, tuple) or not all(
            isinstance(item, EvidenceContribution)
            for item in self.contributions
        ):
            raise TypeError(
                "contributions must be a tuple of EvidenceContribution "
                "instances"
            )
        comparative_score = _require_int(
            self.comparative_score, "comparative_score"
        )

        links = self.hypothesis.evidence
        if len(self.contributions) != len(links):
            raise InvalidReasoningResultError(
                "contributions must contain exactly one item per hypothesis "
                "evidence association"
            )
        for index, (item, link) in enumerate(
            zip(self.contributions, links, strict=True)
        ):
            if item.position != index:
                raise InvalidReasoningResultError(
                    "contribution positions must match hypothesis evidence "
                    "order"
                )
            if item.hypothesis_id != self.hypothesis.hypothesis_id:
                raise InvalidReasoningResultError(
                    "contribution hypothesis_id must match the assessed "
                    "hypothesis"
                )
            if item.evidence_id != link.evidence_id:
                raise InvalidReasoningResultError(
                    "contribution evidence_id must match the hypothesis "
                    "evidence association"
                )
            if item.evidence != link.evidence:
                raise InvalidReasoningResultError(
                    "contribution evidence must equal the hypothesis evidence "
                    "association"
                )
            if item.role is not link.role:
                raise InvalidReasoningResultError(
                    "contribution role must match the hypothesis evidence "
                    "association"
                )

        support_count = sum(
            1
            for item in self.contributions
            if item.role is EvidenceRole.SUPPORTS
        )
        contradict_count = sum(
            1
            for item in self.contributions
            if item.role is EvidenceRole.CONTRADICTS
        )
        expected_score = support_count - contradict_count
        if comparative_score != expected_score:
            raise InvalidReasoningResultError(
                "comparative_score must equal supporting count minus "
                f"contradicting count ({expected_score}), got "
                f"{comparative_score}"
            )
        expected_status = _status_for_counts(support_count, contradict_count)
        if self.status is not expected_status:
            raise InvalidReasoningResultError(
                f"status must be {expected_status.value!r} for the supplied "
                f"contributions, got {self.status.value!r}"
            )
        object.__setattr__(self, "comparative_score", comparative_score)

    @property
    def hypothesis_id(self) -> str:
        """Identifier of the assessed hypothesis."""
        return self.hypothesis.hypothesis_id

    @property
    def supporting_contributions(self) -> tuple[EvidenceContribution, ...]:
        """Supporting evidence contributions in original association order."""
        return tuple(
            item
            for item in self.contributions
            if item.role is EvidenceRole.SUPPORTS
        )

    @property
    def contradicting_contributions(self) -> tuple[EvidenceContribution, ...]:
        """Contradicting contributions in original association order."""
        return tuple(
            item
            for item in self.contributions
            if item.role is EvidenceRole.CONTRADICTS
        )

    @property
    def contextual_contributions(self) -> tuple[EvidenceContribution, ...]:
        """Contextual contributions in original association order."""
        return tuple(
            item
            for item in self.contributions
            if item.role is EvidenceRole.CONTEXTUAL
        )

    @property
    def supporting_evidence_ids(self) -> tuple[str, ...]:
        """Identifiers of supporting evidence in association order."""
        return tuple(
            item.evidence_id for item in self.supporting_contributions
        )

    @property
    def contradicting_evidence_ids(self) -> tuple[str, ...]:
        """Identifiers of contradicting evidence in association order."""
        return tuple(
            item.evidence_id for item in self.contradicting_contributions
        )

    @property
    def contextual_evidence_ids(self) -> tuple[str, ...]:
        """Identifiers of contextual evidence in association order."""
        return tuple(
            item.evidence_id for item in self.contextual_contributions
        )

    @property
    def explanation(self) -> str:
        """Explain the assessment using only its actual evidence roles."""
        supporting = self.supporting_evidence_ids
        contradicting = self.contradicting_evidence_ids
        contextual = self.contextual_evidence_ids
        text = (
            f"Hypothesis {self.hypothesis_id!r} assessed as "
            f"{self.status.value!r}: supporting evidence "
            f"({len(supporting)}): {_format_ids(supporting)}; "
            f"contradicting evidence ({len(contradicting)}): "
            f"{_format_ids(contradicting)}; contextual evidence "
            f"({len(contextual)}, excluded from score): "
            f"{_format_ids(contextual)}; comparative score "
            f"{_format_score(self.comparative_score)}."
        )
        if self.status is ReasoningStatus.SUPPORTED_BY_EVIDENCE:
            text += (
                " Supporting evidence does not prove that the hypothesis is "
                "the root cause."
            )
        elif self.status is ReasoningStatus.CONTRADICTED_BY_EVIDENCE:
            text += (
                " Contradicting evidence does not prove that the hypothesis "
                "is impossible."
            )
        elif self.status is ReasoningStatus.INSUFFICIENT_EVIDENCE:
            text += " No supporting or contradicting evidence is present."
        else:
            text += (
                " Supporting and contradicting evidence are both present; "
                "the conflict is unresolved."
            )
        text += (
            " Comparative scores count one unit per directional association "
            "and are not probabilities, confidence levels, or proof of "
            "causation."
        )
        return text


@dataclass(frozen=True, slots=True)
class HypothesisRanking:
    """Immutable ranking entry for one assessed hypothesis.

    Ranks use competition ordering: hypotheses with equal comparative scores
    share a rank, and the next lower score skips ranks accordingly. ``tied``
    is true exactly when at least one other hypothesis has the same score.
    Ranking order within a tie is canonical by ``hypothesis_id`` only; it does
    not break the tie.

    Attributes:
        hypothesis_id: Identifier of the assessed hypothesis.
        rank: One-based competition rank.
        comparative_score: Score copied from the corresponding assessment.
        status: Reasoning status copied from the corresponding assessment.
        tied: Whether another hypothesis shares this comparative score.
    """

    hypothesis_id: str
    rank: int
    comparative_score: int
    status: ReasoningStatus
    tied: bool

    def __post_init__(self) -> None:
        hypothesis_id = require_text(
            self.hypothesis_id,
            "hypothesis_id",
            InvalidReasoningResultError,
        )
        rank = _require_int(self.rank, "rank")
        if rank < 1:
            raise InvalidReasoningResultError("rank must be positive")
        comparative_score = _require_int(
            self.comparative_score, "comparative_score"
        )
        if not isinstance(self.status, ReasoningStatus):
            raise TypeError(
                "status must be a ReasoningStatus, got "
                f"{type(self.status).__name__}"
            )
        if not isinstance(self.tied, bool):
            raise TypeError(
                f"tied must be a bool, got {type(self.tied).__name__}"
            )
        object.__setattr__(self, "hypothesis_id", hypothesis_id)
        object.__setattr__(self, "rank", rank)
        object.__setattr__(self, "comparative_score", comparative_score)


def _rank_assessments(
    assessments: tuple[HypothesisAssessment, ...],
) -> tuple[
    tuple[HypothesisRanking, ...],
    RankingStatus,
    tuple[str, ...],
]:
    """Build canonical rankings for unique-ID assessments."""
    if not assessments:
        return (), RankingStatus.NO_HYPOTHESES, ()

    ordered = sorted(
        assessments,
        key=lambda item: (-item.comparative_score, item.hypothesis_id),
    )
    score_counts = Counter(
        assessment.comparative_score for assessment in assessments
    )
    ranks_by_score: dict[int, int] = {}
    next_rank = 1
    for score in sorted(score_counts, reverse=True):
        ranks_by_score[score] = next_rank
        next_rank += score_counts[score]

    rankings = tuple(
        HypothesisRanking(
            hypothesis_id=assessment.hypothesis_id,
            rank=ranks_by_score[assessment.comparative_score],
            comparative_score=assessment.comparative_score,
            status=assessment.status,
            tied=score_counts[assessment.comparative_score] > 1,
        )
        for assessment in ordered
    )
    top_score = ordered[0].comparative_score
    leaders = tuple(
        sorted(
            assessment.hypothesis_id
            for assessment in assessments
            if assessment.comparative_score == top_score
        )
    )
    ranking_status = (
        RankingStatus.UNIQUE_LEADER
        if len(leaders) == 1
        else RankingStatus.TIED_LEADERS
    )
    return rankings, ranking_status, leaders


@dataclass(frozen=True, slots=True)
class ReasoningResult:
    """Immutable result of reasoning over a collection of hypotheses.

    Assessments are stored in ascending ``hypothesis_id`` order. Rankings are
    stored by descending comparative score and then ascending hypothesis ID,
    with explicit competition ranks and tie flags. ``leader_ids`` contains
    every hypothesis sharing the highest comparative score, in ascending ID
    order. The result is independent of the order in which hypotheses were
    supplied to the engine.

    ``methodology`` must equal :data:`REASONING_METHODOLOGY`. All other
    fields are validated against the assessments so inconsistent combinations
    cannot be constructed.

    Attributes:
        assessments: One assessment per supplied hypothesis, ordered by
            ascending hypothesis ID.
        rankings: One ranking entry per assessment in canonical ranking order.
        ranking_status: Whether there were no hypotheses, one top-scoring
            leader, or multiple tied top-scoring leaders.
        leader_ids: IDs of all hypotheses at the highest comparative score.
        methodology: Fixed methodology identifier.
    """

    assessments: tuple[HypothesisAssessment, ...]
    rankings: tuple[HypothesisRanking, ...]
    ranking_status: RankingStatus
    leader_ids: tuple[str, ...]
    methodology: str = REASONING_METHODOLOGY

    def __post_init__(self) -> None:
        if not isinstance(self.assessments, tuple) or not all(
            isinstance(item, HypothesisAssessment)
            for item in self.assessments
        ):
            raise TypeError(
                "assessments must be a tuple of HypothesisAssessment "
                "instances"
            )
        if not isinstance(self.rankings, tuple) or not all(
            isinstance(item, HypothesisRanking) for item in self.rankings
        ):
            raise TypeError(
                "rankings must be a tuple of HypothesisRanking instances"
            )
        if not isinstance(self.ranking_status, RankingStatus):
            raise TypeError(
                "ranking_status must be a RankingStatus, got "
                f"{type(self.ranking_status).__name__}"
            )
        if not isinstance(self.leader_ids, tuple) or not all(
            isinstance(identifier, str) for identifier in self.leader_ids
        ):
            raise TypeError("leader_ids must be a tuple of strings")
        if not isinstance(self.methodology, str):
            raise TypeError(
                "methodology must be a str, got "
                f"{type(self.methodology).__name__}"
            )
        if self.methodology != REASONING_METHODOLOGY:
            raise InvalidReasoningResultError(
                f"methodology must be {REASONING_METHODOLOGY!r}, got "
                f"{self.methodology!r}"
            )

        leader_ids = tuple(
            require_text(
                identifier,
                "leader_ids entry",
                InvalidReasoningResultError,
            )
            for identifier in self.leader_ids
        )

        assessment_ids = [
            assessment.hypothesis_id for assessment in self.assessments
        ]
        if len(set(assessment_ids)) != len(assessment_ids):
            raise InvalidReasoningResultError(
                "assessments must not contain duplicate hypothesis IDs"
            )
        if assessment_ids != sorted(assessment_ids):
            raise InvalidReasoningResultError(
                "assessments must be ordered by ascending hypothesis_id"
            )

        expected_rankings, expected_status, expected_leaders = (
            _rank_assessments(self.assessments)
        )
        if self.rankings != expected_rankings:
            raise InvalidReasoningResultError(
                "rankings must match the assessments exactly, ordered by "
                "descending comparative_score then ascending hypothesis_id "
                "with consistent ranks and tie flags"
            )
        if self.ranking_status is not expected_status:
            raise InvalidReasoningResultError(
                f"ranking_status must be {expected_status.value!r} for the "
                f"assessments, got {self.ranking_status.value!r}"
            )
        if leader_ids != expected_leaders:
            raise InvalidReasoningResultError(
                "leader_ids must contain every highest-scoring hypothesis ID "
                "in ascending order"
            )
        object.__setattr__(self, "leader_ids", leader_ids)

    @property
    def hypothesis_count(self) -> int:
        """Number of assessed hypotheses."""
        return len(self.assessments)

    @property
    def is_tied(self) -> bool:
        """Whether multiple hypotheses share the highest comparative score."""
        return self.ranking_status is RankingStatus.TIED_LEADERS

    @property
    def leader(self) -> HypothesisAssessment | None:
        """The unique top-ranked assessment, or ``None`` if tied/empty."""
        if self.ranking_status is not RankingStatus.UNIQUE_LEADER:
            return None
        return self.assessment_for(self.leader_ids[0])

    def assessment_for(self, hypothesis_id: str) -> HypothesisAssessment:
        """Return the assessment for a hypothesis ID.

        Raises:
            KeyError: If no assessment has that identifier.
        """
        for assessment in self.assessments:
            if assessment.hypothesis_id == hypothesis_id:
                return assessment
        raise KeyError(hypothesis_id)

    def ranking_for(self, hypothesis_id: str) -> HypothesisRanking:
        """Return the ranking entry for a hypothesis ID.

        Raises:
            KeyError: If no ranking entry has that identifier.
        """
        for ranking in self.rankings:
            if ranking.hypothesis_id == hypothesis_id:
                return ranking
        raise KeyError(hypothesis_id)

    @property
    def explanation(self) -> str:
        """Explain the deterministic ranking and any unresolved top tie."""
        if not self.assessments:
            return "No hypotheses were supplied; no assessments or ranking were produced."

        groups: list[str] = []
        index = 0
        while index < len(self.rankings):
            rank = self.rankings[index].rank
            group: list[HypothesisRanking] = []
            while (
                index < len(self.rankings)
                and self.rankings[index].rank == rank
            ):
                group.append(self.rankings[index])
                index += 1
            identifiers = tuple(item.hypothesis_id for item in group)
            score = group[0].comparative_score
            tie_marker = " (tied)" if len(group) > 1 else ""
            groups.append(
                f"rank {rank}{tie_marker}: {_format_ids(identifiers)} "
                f"(comparative score {_format_score(score)})"
            )

        text = (
            f"Methodology {REASONING_METHODOLOGY!r} ranks the supplied "
            "hypotheses by descending comparative score (supporting count "
            "minus contradicting count; contextual evidence excluded; one unit "
            "per directional association). Order: "
            + "; ".join(groups)
            + "."
        )
        if self.ranking_status is RankingStatus.TIED_LEADERS:
            top_score = self.assessment_for(self.leader_ids[0]).comparative_score
            text += (
                f" Top rank is tied among {_format_ids(self.leader_ids)} at "
                f"comparative score {_format_score(top_score)}; the tie is "
                "unresolved and no preference is inferred. Identifier order "
                "above is canonical only."
            )
        else:
            leader = self.leader
            assert leader is not None
            text += (
                " Top-ranked hypothesis among the supplied set: "
                f"{leader.hypothesis_id!r} with comparative score "
                f"{_format_score(leader.comparative_score)} and assessment "
                f"{leader.status.value!r}."
            )
        text += (
            " This ranking is a comparative heuristic over the supplied "
            "evidence, not a probability, confidence level, or proof of "
            "causation."
        )
        return text
