"""Deterministic reporting engine over Sprint 10 reasoning results.

The reporter is stateless and converts an already validated
:class:`ReasoningResult` into an immutable :class:`RootCauseReport`. It does
not re-run reasoning, alter rankings, interpret evidence text, or infer any
new causal claims.
"""

from __future__ import annotations

from collections import Counter

from .enums import EvidenceRole
from .reports import (
    HypothesisExplanation,
    RankingExplanation,
    ReportSummary,
    RootCauseReport,
)
from .results import (
    REASONING_METHODOLOGY,
    RankingStatus,
    ReasoningResult,
    ReasoningStatus,
)

__all__ = ["RootCauseReporter"]


def _build_summary(
    explanations: tuple[HypothesisExplanation, ...],
    ranking_explanation: RankingExplanation,
) -> ReportSummary:
    status_counts = Counter(
        explanation.status for explanation in explanations
    )
    role_counts = Counter(
        contribution.role
        for explanation in explanations
        for contribution in explanation.assessment.contributions
    )
    association_count = sum(
        len(explanation.assessment.contributions)
        for explanation in explanations
    )
    return ReportSummary(
        hypothesis_count=len(explanations),
        supported_by_evidence_count=status_counts.get(
            ReasoningStatus.SUPPORTED_BY_EVIDENCE, 0
        ),
        contradicted_by_evidence_count=status_counts.get(
            ReasoningStatus.CONTRADICTED_BY_EVIDENCE, 0
        ),
        insufficient_evidence_count=status_counts.get(
            ReasoningStatus.INSUFFICIENT_EVIDENCE, 0
        ),
        conflicting_evidence_count=status_counts.get(
            ReasoningStatus.CONFLICTING_EVIDENCE, 0
        ),
        evidence_association_count=association_count,
        supporting_association_count=role_counts.get(
            EvidenceRole.SUPPORTS, 0
        ),
        contradicting_association_count=role_counts.get(
            EvidenceRole.CONTRADICTS, 0
        ),
        contextual_association_count=role_counts.get(
            EvidenceRole.CONTEXTUAL, 0
        ),
        ranking_status=ranking_explanation.ranking_status,
        leader_ids=ranking_explanation.leader_ids,
    )


class RootCauseReporter:
    """Stateless deterministic reporter for root-cause reasoning results.

    The reporter consumes a Sprint 10 :class:`ReasoningResult` exactly as
    produced by :class:`RootCauseReasoner` and produces a Sprint 11
    :class:`RootCauseReport`. It performs no causal inference, evidence
    weighting, or text interpretation, and it never mutates the supplied
    reasoning result.
    """

    __slots__ = ()

    @property
    def methodology(self) -> str:
        """Identifier of the reasoning methodology being reported."""
        return REASONING_METHODOLOGY

    def generate(self, result: ReasoningResult) -> RootCauseReport:
        """Build a canonical, evidence-traceable report for a reasoning result.

        Args:
            result: An immutable Sprint 10 :class:`ReasoningResult`.

        Returns:
            A new immutable :class:`RootCauseReport` with explanations in
            ascending hypothesis-ID order, a canonical ranking explanation,
            a report summary, and fixed methodological limitations.

        Raises:
            TypeError: If ``result`` is not a :class:`ReasoningResult`.
        """
        if not isinstance(result, ReasoningResult):
            raise TypeError(
                "result must be a ReasoningResult, got "
                f"{type(result).__name__}"
            )

        rankings_by_id = {
            ranking.hypothesis_id: ranking for ranking in result.rankings
        }
        explanations = tuple(
            HypothesisExplanation(
                assessment=assessment,
                ranking=rankings_by_id[assessment.hypothesis_id],
            )
            for assessment in result.assessments
        )
        ranking_explanation = RankingExplanation(
            ranking_status=result.ranking_status,
            leader_ids=result.leader_ids,
            rankings=result.rankings,
        )
        summary = _build_summary(explanations, ranking_explanation)
        return RootCauseReport(
            explanations=explanations,
            ranking_explanation=ranking_explanation,
            summary=summary,
            methodology=result.methodology,
        )
