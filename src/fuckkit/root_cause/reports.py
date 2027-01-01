"""Immutable, validated explanation and reporting models for root causes.

Sprint 11 adds a reporting layer on top of the Sprint 9 hypothesis/evidence
models and the Sprint 10 reasoning results. Report models reuse those existing
models instead of copying their data: a report pairs each existing
``HypothesisAssessment`` with its ``HypothesisRanking``, wraps every
``EvidenceContribution`` in an explicit traceability entry, and summarizes the
deterministic ranking. Nothing in this module performs causal discovery,
evidence interpretation, or probability estimation.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Final

from .enums import EvidenceRole, HypothesisStatus
from .errors import InvalidReportError
from .models import Evidence, RootCauseHypothesis
from .results import (
    REASONING_METHODOLOGY,
    EvidenceContribution,
    HypothesisAssessment,
    HypothesisRanking,
    RankingStatus,
    ReasoningStatus,
)
from .validation import require_text

__all__ = [
    "REPORT_LIMITATIONS",
    "EvidenceTrace",
    "HypothesisExplanation",
    "RankingExplanation",
    "ReportSummary",
    "RootCauseReport",
]

REPORT_LIMITATIONS: Final[tuple[str, ...]] = (
    "Reports explain only caller-supplied hypotheses, evidence associations, "
    "roles, and Sprint 10 reasoning results; they perform no causal discovery, "
    "evidence extraction, or text interpretation.",
    "Evidence roles and comparative scores are deterministic inputs, not "
    "probabilities, confidence levels, or proof of causation; supporting "
    "evidence does not confirm a hypothesis and contradicting evidence does "
    "not reject one.",
    "Rankings compare integer comparative scores only within the supplied "
    "hypothesis set; ties remain unresolved and canonical hypothesis-id "
    "ordering is never used to choose a winner.",
    "Evidence content, type, and provenance are preserved for traceability "
    "but are not used to infer reliability, importance, strength, or semantic "
    "meaning.",
    "The report does not verify that evidence is truthful, independent, "
    "current, sufficient, or causally connected to a failure, and it does not "
    "provide remediation or monitoring.",
)

_STATUS_LIMITATIONS: Final[dict[ReasoningStatus, str]] = {
    ReasoningStatus.SUPPORTED_BY_EVIDENCE: (
        "Supporting evidence does not prove that the hypothesis is true or "
        "the root cause."
    ),
    ReasoningStatus.CONTRADICTED_BY_EVIDENCE: (
        "Contradicting evidence does not prove that the hypothesis is false "
        "or impossible."
    ),
    ReasoningStatus.INSUFFICIENT_EVIDENCE: (
        "Absence of supporting or contradicting evidence does not show that "
        "the hypothesis is false, safe, or low risk."
    ),
    ReasoningStatus.CONFLICTING_EVIDENCE: (
        "The conflict between supporting and contradicting evidence remains "
        "unresolved and is not removed by a net score."
    ),
}

_GENERAL_HYPOTHESIS_LIMITATIONS: Final[tuple[str, ...]] = (
    "The comparative score is a count difference of supplied directional "
    "associations, not a probability, confidence level, or proof of causation.",
    "Evidence roles are caller-supplied claims; the report does not infer "
    "reliability, importance, or meaning from evidence content, type, or "
    "source.",
)


def _format_score(score: int) -> str:
    return f"{score:+d}" if score else "0"


def _format_ids(identifiers: tuple[str, ...]) -> str:
    if not identifiers:
        return "none"
    return ", ".join(repr(identifier) for identifier in identifiers)


def _quantity(count: int, singular: str, plural: str | None = None) -> str:
    if count == 1:
        return f"{count} {singular}"
    return f"{count} {plural if plural is not None else singular + 's'}"


def _require_non_negative_int(value: object, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(
            f"{field_name} must be an int, got {type(value).__name__}"
        )
    if value < 0:
        raise InvalidReportError(f"{field_name} must be non-negative")
    return value


def _require_string_tuple(value: object, field_name: str) -> tuple[str, ...]:
    if not isinstance(value, tuple) or not all(
        isinstance(item, str) for item in value
    ):
        raise TypeError(f"{field_name} must be a tuple of strings")
    normalized = tuple(
        require_text(item, f"{field_name} entry", InvalidReportError)
        for item in value
    )
    if len(set(normalized)) != len(normalized):
        raise InvalidReportError(
            f"{field_name} must not contain duplicate identifiers"
        )
    if list(normalized) != sorted(normalized):
        raise InvalidReportError(
            f"{field_name} must be ordered by ascending hypothesis_id"
        )
    return normalized


@dataclass(frozen=True, slots=True)
class EvidenceTrace:
    """Immutable, traceable report view of one evidence association.

    The trace wraps the original Sprint 10 :class:`EvidenceContribution`
    without copying or mutating its data. It exposes the original immutable
    :class:`Evidence` object together with its identifier, type, role,
    provenance source, position in the hypothesis's association tuple, and
    fixed unit contribution. Narrative text never interprets evidence content
    or infers reliability from it.
    """

    evidence_contribution: EvidenceContribution

    def __post_init__(self) -> None:
        if not isinstance(self.evidence_contribution, EvidenceContribution):
            raise TypeError(
                "evidence_contribution must be an EvidenceContribution "
                f"instance, got {type(self.evidence_contribution).__name__}"
            )

    @property
    def hypothesis_id(self) -> str:
        """Associated hypothesis identifier."""
        return self.evidence_contribution.hypothesis_id

    @property
    def evidence(self) -> Evidence:
        """Original immutable evidence record."""
        return self.evidence_contribution.evidence

    @property
    def evidence_id(self) -> str:
        """Identifier of the original evidence record."""
        return self.evidence_contribution.evidence_id

    @property
    def evidence_type(self) -> str:
        """Evidence type label preserved from the original evidence."""
        return self.evidence_contribution.evidence_type

    @property
    def role(self) -> EvidenceRole:
        """Caller-supplied association role."""
        return self.evidence_contribution.role

    @property
    def source(self) -> str:
        """Provenance source preserved from the original evidence."""
        return self.evidence.source

    @property
    def content(self) -> str:
        """Original validated evidence content, preserved verbatim."""
        return self.evidence.content

    @property
    def position(self) -> int:
        """Zero-based position in the hypothesis's association tuple."""
        return self.evidence_contribution.position

    @property
    def contribution(self) -> int:
        """Fixed unit contribution (+1, -1, or 0) for the association."""
        return self.evidence_contribution.contribution

    @property
    def explanation(self) -> str:
        """Explain one association using only stored identifiers and roles."""
        if self.role is EvidenceRole.SUPPORTS:
            action = f"supports hypothesis {self.hypothesis_id!r}"
        elif self.role is EvidenceRole.CONTRADICTS:
            action = f"contradicts hypothesis {self.hypothesis_id!r}"
        else:
            action = f"is contextual for hypothesis {self.hypothesis_id!r}"
        text = (
            f"Evidence {self.evidence_id!r} (type {self.evidence_type!r}, "
            f"source {self.source!r}) {action} with contribution "
            f"{_format_score(self.contribution)} at position {self.position}."
        )
        if self.role is EvidenceRole.CONTEXTUAL:
            text += (
                " Contextual evidence is excluded from the comparative score."
            )
        return text


@dataclass(frozen=True, slots=True)
class HypothesisExplanation:
    """Immutable explanation pairing one assessment with its ranking entry.

    The original Sprint 10 :class:`HypothesisAssessment` and
    :class:`HypothesisRanking` are retained without duplication. The ranking
    entry must belong to the same hypothesis and copy the assessment's status
    and comparative score exactly.
    """

    assessment: HypothesisAssessment
    ranking: HypothesisRanking

    def __post_init__(self) -> None:
        if not isinstance(self.assessment, HypothesisAssessment):
            raise TypeError(
                "assessment must be a HypothesisAssessment instance, got "
                f"{type(self.assessment).__name__}"
            )
        if not isinstance(self.ranking, HypothesisRanking):
            raise TypeError(
                "ranking must be a HypothesisRanking instance, got "
                f"{type(self.ranking).__name__}"
            )
        if self.ranking.hypothesis_id != self.assessment.hypothesis_id:
            raise InvalidReportError(
                "ranking hypothesis_id must match assessment hypothesis_id"
            )
        if self.ranking.comparative_score != self.assessment.comparative_score:
            raise InvalidReportError(
                "ranking comparative_score must match assessment "
                "comparative_score"
            )
        if self.ranking.status is not self.assessment.status:
            raise InvalidReportError(
                "ranking status must match assessment status"
            )

    @property
    def hypothesis(self) -> RootCauseHypothesis:
        """Original Sprint 9 hypothesis being explained."""
        return self.assessment.hypothesis

    @property
    def hypothesis_id(self) -> str:
        """Identifier of the explained hypothesis."""
        return self.assessment.hypothesis_id

    @property
    def description(self) -> str:
        """Caller-supplied hypothesis description, preserved verbatim."""
        return self.assessment.hypothesis.description

    @property
    def category(self) -> str | None:
        """Optional caller-supplied hypothesis category."""
        return self.assessment.hypothesis.category

    @property
    def rationale(self) -> str | None:
        """Optional caller-supplied rationale, preserved but not evaluated."""
        return self.assessment.hypothesis.rationale

    @property
    def hypothesis_status(self) -> HypothesisStatus:
        """Original Sprint 9 hypothesis status, preserved unchanged."""
        return self.assessment.hypothesis.status

    @property
    def status(self) -> ReasoningStatus:
        """Sprint 10 reasoning status of the assessment."""
        return self.assessment.status

    @property
    def comparative_score(self) -> int:
        """Sprint 10 comparative score of the assessment."""
        return self.assessment.comparative_score

    @property
    def rank(self) -> int:
        """One-based competition rank of the hypothesis."""
        return self.ranking.rank

    @property
    def tied(self) -> bool:
        """Whether another hypothesis shares this comparative score."""
        return self.ranking.tied

    @property
    def is_leader(self) -> bool:
        """Whether this hypothesis occupies rank 1 (unique or tied)."""
        return self.ranking.rank == 1

    @property
    def evidence_traces(self) -> tuple[EvidenceTrace, ...]:
        """All associations in original hypothesis association order."""
        return tuple(
            EvidenceTrace(item) for item in self.assessment.contributions
        )

    @property
    def supporting_evidence(self) -> tuple[EvidenceTrace, ...]:
        """Trace entries for associations with role ``SUPPORTS``."""
        return tuple(
            trace
            for trace in self.evidence_traces
            if trace.role is EvidenceRole.SUPPORTS
        )

    @property
    def contradicting_evidence(self) -> tuple[EvidenceTrace, ...]:
        """Trace entries for associations with role ``CONTRADICTS``."""
        return tuple(
            trace
            for trace in self.evidence_traces
            if trace.role is EvidenceRole.CONTRADICTS
        )

    @property
    def contextual_evidence(self) -> tuple[EvidenceTrace, ...]:
        """Trace entries for associations with role ``CONTEXTUAL``."""
        return tuple(
            trace
            for trace in self.evidence_traces
            if trace.role is EvidenceRole.CONTEXTUAL
        )

    @property
    def supporting_evidence_ids(self) -> tuple[str, ...]:
        """Identifiers of supporting evidence in association order."""
        return self.assessment.supporting_evidence_ids

    @property
    def contradicting_evidence_ids(self) -> tuple[str, ...]:
        """Identifiers of contradicting evidence in association order."""
        return self.assessment.contradicting_evidence_ids

    @property
    def contextual_evidence_ids(self) -> tuple[str, ...]:
        """Identifiers of contextual evidence in association order."""
        return self.assessment.contextual_evidence_ids

    @property
    def assessment_explanation(self) -> str:
        """Reuse the deterministic Sprint 10 assessment explanation."""
        return self.assessment.explanation

    @property
    def limitations(self) -> tuple[str, ...]:
        """Explicit limitations for this hypothesis explanation."""
        return (_STATUS_LIMITATIONS[self.status],) + (
            _GENERAL_HYPOTHESIS_LIMITATIONS
        )

    @property
    def explanation(self) -> str:
        """Deterministic human-readable explanation of this hypothesis."""
        category = (
            f", category {self.category!r}"
            if self.category is not None
            else ""
        )
        tied_label = " (tied)" if self.tied else ""
        support_text = _format_trace_group(
            "Supporting evidence", self.supporting_evidence
        )
        contradiction_text = _format_trace_group(
            "Contradicting evidence", self.contradicting_evidence
        )
        context_text = _format_trace_group(
            "Contextual evidence",
            self.contextual_evidence,
            contextual=True,
        )
        return (
            f"Hypothesis {self.hypothesis_id!r} "
            f"({self.description!r}{category}) assessed as "
            f"{self.status.value!r} with comparative score "
            f"{_format_score(self.comparative_score)} at competition rank "
            f"{self.rank}{tied_label}. {support_text} "
            f"{contradiction_text} {context_text} "
            f"Assessment: {self.assessment.explanation} "
            "Limitations: " + " ".join(self.limitations)
        )


def _format_trace_group(
    label: str,
    traces: tuple[EvidenceTrace, ...],
    *,
    contextual: bool = False,
) -> str:
    if not traces:
        return f"{label} (0): none."
    entries = "; ".join(
        f"{trace.evidence_id!r} (type {trace.evidence_type!r}, "
        f"source {trace.source!r}, role {trace.role.value!r}, "
        f"position {trace.position}, contribution "
        f"{_format_score(trace.contribution)})"
        for trace in traces
    )
    text = f"{label} ({len(traces)}): {entries}."
    if contextual:
        text += " Contextual evidence is excluded from the comparative score."
    return text


@dataclass(frozen=True, slots=True)
class RankingExplanation:
    """Immutable explanation of a canonical competition ranking.

    ``rankings`` must be the canonical ranking order: descending comparative
    score, then ascending hypothesis ID. Competition ranks and tie flags must
    be internally consistent, and ``ranking_status`` and ``leader_ids`` are
    re-derived and validated. A top tie never yields a single winner.
    """

    ranking_status: RankingStatus
    leader_ids: tuple[str, ...]
    rankings: tuple[HypothesisRanking, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.ranking_status, RankingStatus):
            raise TypeError(
                "ranking_status must be a RankingStatus, got "
                f"{type(self.ranking_status).__name__}"
            )
        leader_ids = _require_string_tuple(self.leader_ids, "leader_ids")
        if not isinstance(self.rankings, tuple) or not all(
            isinstance(item, HypothesisRanking) for item in self.rankings
        ):
            raise TypeError(
                "rankings must be a tuple of HypothesisRanking instances"
            )

        ranking_ids = tuple(item.hypothesis_id for item in self.rankings)
        if len(set(ranking_ids)) != len(ranking_ids):
            raise InvalidReportError(
                "rankings must not contain duplicate hypothesis IDs"
            )
        expected_order = tuple(
            sorted(
                self.rankings,
                key=lambda item: (-item.comparative_score, item.hypothesis_id),
            )
        )
        if self.rankings != expected_order:
            raise InvalidReportError(
                "rankings must be ordered by descending comparative_score "
                "then ascending hypothesis_id"
            )

        score_counts = Counter(
            item.comparative_score for item in self.rankings
        )
        ranks_by_score: dict[int, int] = {}
        next_rank = 1
        for score in sorted(score_counts, reverse=True):
            ranks_by_score[score] = next_rank
            next_rank += score_counts[score]
        for item in self.rankings:
            expected_rank = ranks_by_score[item.comparative_score]
            if item.rank != expected_rank:
                raise InvalidReportError(
                    "ranking rank must use competition ordering consistent "
                    "with comparative scores"
                )
            expected_tied = score_counts[item.comparative_score] > 1
            if item.tied is not expected_tied:
                raise InvalidReportError(
                    "ranking tied flag must match whether another hypothesis "
                    "shares the comparative score"
                )

        if not self.rankings:
            expected_status = RankingStatus.NO_HYPOTHESES
            expected_leaders: tuple[str, ...] = ()
        else:
            top_score = self.rankings[0].comparative_score
            expected_leaders = tuple(
                sorted(
                    item.hypothesis_id
                    for item in self.rankings
                    if item.comparative_score == top_score
                )
            )
            expected_status = (
                RankingStatus.UNIQUE_LEADER
                if len(expected_leaders) == 1
                else RankingStatus.TIED_LEADERS
            )
        if self.ranking_status is not expected_status:
            raise InvalidReportError(
                f"ranking_status must be {expected_status.value!r} for the "
                f"rankings, got {self.ranking_status.value!r}"
            )
        if leader_ids != expected_leaders:
            raise InvalidReportError(
                "leader_ids must contain every highest-scoring hypothesis ID "
                "in ascending order"
            )

        object.__setattr__(self, "leader_ids", leader_ids)

    @property
    def top_score(self) -> int | None:
        """Highest comparative score, or ``None`` when there is no ranking."""
        if not self.rankings:
            return None
        return self.rankings[0].comparative_score

    @property
    def unique_leader_id(self) -> str | None:
        """Sole leader ID when there is a unique leader, otherwise ``None``."""
        if self.ranking_status is not RankingStatus.UNIQUE_LEADER:
            return None
        return self.leader_ids[0]

    @property
    def non_leader_ids(self) -> tuple[str, ...]:
        """Ranked hypothesis IDs that do not occupy rank 1."""
        return tuple(
            item.hypothesis_id
            for item in self.rankings
            if item.rank != 1
        )

    def score_difference_from_top(self, hypothesis_id: str) -> int:
        """Return how far a hypothesis's comparative score is below the top.

        Raises:
            KeyError: If no ranking entry has the given identifier.
        """
        if not self.rankings:
            raise KeyError(hypothesis_id)
        for item in self.rankings:
            if item.hypothesis_id == hypothesis_id:
                return self.rankings[0].comparative_score - (
                    item.comparative_score
                )
        raise KeyError(hypothesis_id)

    @property
    def explanation(self) -> str:
        """Explain leaders, non-leaders, positions, and score differences."""
        if not self.rankings:
            return (
                "No hypotheses were supplied; there are no ranking positions, "
                "leaders, non-leading hypotheses, or comparative score "
                "differences."
            )

        top_score = self.rankings[0].comparative_score
        group_texts: list[str] = []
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
            difference = top_score - score
            tie_label = " (tied)" if len(group) > 1 else ""
            group_texts.append(
                f"rank {rank}{tie_label}: {_format_ids(identifiers)} "
                f"(comparative score {_format_score(score)}; "
                f"difference from top: {difference})"
            )

        if self.ranking_status is RankingStatus.UNIQUE_LEADER:
            leader_text = (
                f"Unique leader: {self.leader_ids[0]!r} at rank 1 with "
                f"comparative score {_format_score(top_score)}."
            )
        else:
            leader_text = (
                f"Tied leaders: {_format_ids(self.leader_ids)} share rank 1 "
                f"at comparative score {_format_score(top_score)}; the tie is "
                "unresolved and no winner is selected. Canonical identifier "
                "order is not a preference."
            )

        non_leaders = self.non_leader_ids
        if non_leaders:
            non_leader_text = (
                f"Non-leading hypotheses: {_format_ids(non_leaders)}."
            )
        else:
            non_leader_text = "Non-leading hypotheses: none."

        return (
            "Ranking under competition ordering (descending comparative "
            "score; canonical ascending hypothesis_id for tied entries only): "
            + "; ".join(group_texts)
            + ". "
            + leader_text
            + " "
            + non_leader_text
            + " Comparative score differences count only supplied directional "
            "evidence associations and are not probabilities or proof of "
            "causation."
        )


@dataclass(frozen=True, slots=True)
class ReportSummary:
    """Immutable report-level counts and ranking outcome."""

    hypothesis_count: int
    supported_by_evidence_count: int
    contradicted_by_evidence_count: int
    insufficient_evidence_count: int
    conflicting_evidence_count: int
    evidence_association_count: int
    supporting_association_count: int
    contradicting_association_count: int
    contextual_association_count: int
    ranking_status: RankingStatus
    leader_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        integer_fields = (
            "hypothesis_count",
            "supported_by_evidence_count",
            "contradicted_by_evidence_count",
            "insufficient_evidence_count",
            "conflicting_evidence_count",
            "evidence_association_count",
            "supporting_association_count",
            "contradicting_association_count",
            "contextual_association_count",
        )
        for field_name in integer_fields:
            _require_non_negative_int(
                getattr(self, field_name), field_name
            )
        if not isinstance(self.ranking_status, RankingStatus):
            raise TypeError(
                "ranking_status must be a RankingStatus, got "
                f"{type(self.ranking_status).__name__}"
            )
        leader_ids = _require_string_tuple(self.leader_ids, "leader_ids")

        status_total = (
            self.supported_by_evidence_count
            + self.contradicted_by_evidence_count
            + self.insufficient_evidence_count
            + self.conflicting_evidence_count
        )
        if status_total != self.hypothesis_count:
            raise InvalidReportError(
                "status counts must sum to hypothesis_count"
            )
        role_total = (
            self.supporting_association_count
            + self.contradicting_association_count
            + self.contextual_association_count
        )
        if role_total != self.evidence_association_count:
            raise InvalidReportError(
                "role association counts must sum to "
                "evidence_association_count"
            )
        if self.hypothesis_count == 0:
            if self.evidence_association_count != 0:
                raise InvalidReportError(
                    "evidence_association_count must be 0 when there are no "
                    "hypotheses"
                )
            if self.ranking_status is not RankingStatus.NO_HYPOTHESES:
                raise InvalidReportError(
                    "ranking_status must be 'no_hypotheses' when there are no "
                    "hypotheses"
                )
            if leader_ids:
                raise InvalidReportError(
                    "leader_ids must be empty when there are no hypotheses"
                )
        else:
            if self.ranking_status is RankingStatus.NO_HYPOTHESES:
                raise InvalidReportError(
                    "ranking_status must not be 'no_hypotheses' when "
                    "hypotheses are present"
                )
            if self.ranking_status is RankingStatus.UNIQUE_LEADER:
                if len(leader_ids) != 1:
                    raise InvalidReportError(
                        "leader_ids must contain exactly one identifier for a "
                        "unique leader"
                    )
            elif len(leader_ids) < 2:
                raise InvalidReportError(
                    "leader_ids must contain at least two identifiers for "
                    "tied leaders"
                )
            if len(leader_ids) > self.hypothesis_count:
                raise InvalidReportError(
                    "leader_ids cannot exceed hypothesis_count"
                )

        object.__setattr__(self, "leader_ids", leader_ids)

    @property
    def explanation(self) -> str:
        """Deterministic human-readable report summary."""
        if self.hypothesis_count == 0:
            return (
                "Summary: 0 hypotheses, 0 evidence associations, ranking "
                "status 'no_hypotheses', and no leaders."
            )
        return (
            f"Summary: {_quantity(self.hypothesis_count, 'hypothesis', 'hypotheses')} "
            f"assessed: {self.supported_by_evidence_count} "
            "supported_by_evidence, "
            f"{self.contradicted_by_evidence_count} "
            "contradicted_by_evidence, "
            f"{self.insufficient_evidence_count} insufficient_evidence, "
            f"{self.conflicting_evidence_count} conflicting_evidence; "
            f"{_quantity(self.evidence_association_count, 'evidence association')} "
            f"({self.supporting_association_count} supporting, "
            f"{self.contradicting_association_count} contradicting, "
            f"{self.contextual_association_count} contextual); ranking status "
            f"{self.ranking_status.value!r} with leaders "
            f"{_format_ids(self.leader_ids)}."
        )


@dataclass(frozen=True, slots=True)
class RootCauseReport:
    """Immutable, validated Sprint 11 root-cause explanation report.

    The report contains one :class:`HypothesisExplanation` per assessed
    hypothesis in ascending hypothesis-ID order, a canonical
    :class:`RankingExplanation`, a :class:`ReportSummary`, and the fixed
    :data:`REPORT_LIMITATIONS`. All cross-component relationships are
    validated at construction so malformed or inconsistent reports cannot be
    represented.
    """

    explanations: tuple[HypothesisExplanation, ...]
    ranking_explanation: RankingExplanation
    summary: ReportSummary
    methodology: str = REASONING_METHODOLOGY

    def __post_init__(self) -> None:
        if not isinstance(self.explanations, tuple) or not all(
            isinstance(item, HypothesisExplanation)
            for item in self.explanations
        ):
            raise TypeError(
                "explanations must be a tuple of HypothesisExplanation "
                "instances"
            )
        if not isinstance(self.ranking_explanation, RankingExplanation):
            raise TypeError(
                "ranking_explanation must be a RankingExplanation instance, "
                f"got {type(self.ranking_explanation).__name__}"
            )
        if not isinstance(self.summary, ReportSummary):
            raise TypeError(
                "summary must be a ReportSummary instance, got "
                f"{type(self.summary).__name__}"
            )
        if not isinstance(self.methodology, str):
            raise TypeError(
                "methodology must be a str, got "
                f"{type(self.methodology).__name__}"
            )
        if self.methodology != REASONING_METHODOLOGY:
            raise InvalidReportError(
                f"methodology must be {REASONING_METHODOLOGY!r}, got "
                f"{self.methodology!r}"
            )

        explanation_ids = tuple(
            explanation.hypothesis_id for explanation in self.explanations
        )
        if len(set(explanation_ids)) != len(explanation_ids):
            raise InvalidReportError(
                "explanations must not contain duplicate hypothesis IDs"
            )
        if explanation_ids != tuple(sorted(explanation_ids)):
            raise InvalidReportError(
                "explanations must be ordered by ascending hypothesis_id"
            )

        rankings_by_id = {
            ranking.hypothesis_id: ranking
            for ranking in self.ranking_explanation.rankings
        }
        if set(rankings_by_id) != set(explanation_ids):
            raise InvalidReportError(
                "ranking_explanation must contain exactly one ranking entry "
                "per hypothesis explanation"
            )
        for explanation in self.explanations:
            if (
                rankings_by_id[explanation.hypothesis_id]
                != explanation.ranking
            ):
                raise InvalidReportError(
                    "each explanation ranking must match the corresponding "
                    "ranking_explanation entry"
                )

        status_counts = Counter(
            explanation.status for explanation in self.explanations
        )
        expected_status_counts = {
            "supported_by_evidence_count": status_counts.get(
                ReasoningStatus.SUPPORTED_BY_EVIDENCE, 0
            ),
            "contradicted_by_evidence_count": status_counts.get(
                ReasoningStatus.CONTRADICTED_BY_EVIDENCE, 0
            ),
            "insufficient_evidence_count": status_counts.get(
                ReasoningStatus.INSUFFICIENT_EVIDENCE, 0
            ),
            "conflicting_evidence_count": status_counts.get(
                ReasoningStatus.CONFLICTING_EVIDENCE, 0
            ),
        }
        for field_name, expected in expected_status_counts.items():
            if getattr(self.summary, field_name) != expected:
                raise InvalidReportError(
                    f"summary {field_name} must match the explanations "
                    f"({expected})"
                )

        role_counts = Counter(
            contribution.role
            for explanation in self.explanations
            for contribution in explanation.assessment.contributions
        )
        expected_role_counts = {
            "supporting_association_count": role_counts.get(
                EvidenceRole.SUPPORTS, 0
            ),
            "contradicting_association_count": role_counts.get(
                EvidenceRole.CONTRADICTS, 0
            ),
            "contextual_association_count": role_counts.get(
                EvidenceRole.CONTEXTUAL, 0
            ),
        }
        for field_name, expected in expected_role_counts.items():
            if getattr(self.summary, field_name) != expected:
                raise InvalidReportError(
                    f"summary {field_name} must match the explanations "
                    f"({expected})"
                )
        association_count = sum(
            len(explanation.assessment.contributions)
            for explanation in self.explanations
        )
        if self.summary.evidence_association_count != association_count:
            raise InvalidReportError(
                "summary evidence_association_count must match the "
                f"explanations ({association_count})"
            )
        if self.summary.hypothesis_count != len(self.explanations):
            raise InvalidReportError(
                "summary hypothesis_count must match the explanations "
                f"({len(self.explanations)})"
            )
        if (
            self.summary.ranking_status
            is not self.ranking_explanation.ranking_status
        ):
            raise InvalidReportError(
                "summary ranking_status must match ranking_explanation"
            )
        if self.summary.leader_ids != self.ranking_explanation.leader_ids:
            raise InvalidReportError(
                "summary leader_ids must match ranking_explanation"
            )

    @property
    def limitations(self) -> tuple[str, ...]:
        """Fixed explicit methodological limitations for every report."""
        return REPORT_LIMITATIONS

    @property
    def hypothesis_ids(self) -> tuple[str, ...]:
        """Explained hypothesis identifiers in ascending order."""
        return tuple(
            explanation.hypothesis_id for explanation in self.explanations
        )

    @property
    def hypothesis_count(self) -> int:
        """Number of explained hypotheses."""
        return len(self.explanations)

    @property
    def ranking_status(self) -> RankingStatus:
        """Top-level ranking status copied from the ranking explanation."""
        return self.ranking_explanation.ranking_status

    @property
    def leader_ids(self) -> tuple[str, ...]:
        """All leader identifiers in canonical ascending order."""
        return self.ranking_explanation.leader_ids

    @property
    def evidence_traces(self) -> tuple[EvidenceTrace, ...]:
        """All evidence traces in hypothesis-ID then association order."""
        return tuple(
            trace
            for explanation in self.explanations
            for trace in explanation.evidence_traces
        )

    def explanation_for(self, hypothesis_id: str) -> HypothesisExplanation:
        """Return the explanation for a hypothesis ID.

        Raises:
            KeyError: If no explanation has that identifier.
        """
        for explanation in self.explanations:
            if explanation.hypothesis_id == hypothesis_id:
                return explanation
        raise KeyError(hypothesis_id)

    @property
    def explanation(self) -> str:
        """Deterministic human-readable explanation of the full report."""
        sections = [
            f"Root-cause report under reasoning methodology "
            f"{self.methodology!r}.",
            self.summary.explanation,
            self.ranking_explanation.explanation,
        ]
        if self.explanations:
            sections.extend(
                explanation.explanation
                for explanation in self.explanations
            )
        else:
            sections.append("No hypothesis explanations are present.")
        sections.append(
            "Methodological limitations: " + " ".join(self.limitations)
        )
        return "\n\n".join(sections)
