"""Deterministic root-cause reasoning over Sprint 9 hypotheses and evidence.

The engine is stateless and performs no causal discovery, text interpretation,
or probability estimation. It evaluates caller-supplied evidence roles using
one transparent integer heuristic: each supporting association contributes
``+1``, each contradicting association contributes ``-1``, and contextual
evidence contributes ``0``. Results preserve every evidence identifier and the
original Sprint 9 hypothesis without mutation.
"""

from __future__ import annotations

from collections.abc import Iterable

from .errors import DuplicateHypothesisError
from .models import RootCauseHypothesis
from .results import (
    REASONING_METHODOLOGY,
    EvidenceContribution,
    HypothesisAssessment,
    ReasoningResult,
    _contribution_for_role,
    _rank_assessments,
    _status_for_counts,
)

__all__ = ["RootCauseReasoner"]


def _assess_hypothesis(
    hypothesis: RootCauseHypothesis,
) -> HypothesisAssessment:
    contributions: list[EvidenceContribution] = []
    support_count = 0
    contradict_count = 0
    for position, link in enumerate(hypothesis.evidence):
        value = _contribution_for_role(link.role)
        contributions.append(
            EvidenceContribution(
                hypothesis_id=hypothesis.hypothesis_id,
                evidence=link.evidence,
                role=link.role,
                position=position,
                contribution=value,
            )
        )
        if value > 0:
            support_count += 1
        elif value < 0:
            contradict_count += 1
    return HypothesisAssessment(
        hypothesis=hypothesis,
        status=_status_for_counts(support_count, contradict_count),
        contributions=tuple(contributions),
        comparative_score=support_count - contradict_count,
    )


class RootCauseReasoner:
    """Stateless deterministic evaluator for competing root-cause hypotheses.

    The engine evaluates only the evidence associations already validated by
    Sprint 9. It uses :data:`REASONING_METHODOLOGY`, which assigns equal unit
    weight to every supporting or contradicting association, excludes
    contextual evidence from the score, and never infers reliability, strength,
    or relevance from evidence text, type, source, or hypothesis rationale.
    """

    __slots__ = ()

    @property
    def methodology(self) -> str:
        """Identifier of the fixed methodology used by this reasoner."""
        return REASONING_METHODOLOGY

    def evaluate(
        self, hypotheses: Iterable[RootCauseHypothesis]
    ) -> ReasoningResult:
        """Assess and rank hypotheses using the fixed evidence-balance method.

        Hypotheses may be supplied in any order as an iterable, with no
        duplicate ``hypothesis_id`` values. The returned result is canonical:
        assessments are ordered by ascending hypothesis ID, and rankings by
        descending comparative score then ascending hypothesis ID. Equal
        scores remain explicitly tied. An empty iterable is a valid input and
        produces an explicit ``NO_HYPOTHESES`` result.

        Args:
            hypotheses: Iterable of Sprint 9
                :class:`RootCauseHypothesis` instances. Evidence may be reused
                across hypotheses; associations within one hypothesis are
                already validated by Sprint 9.

        Returns:
            An immutable :class:`ReasoningResult` containing contributions,
            assessments, rankings, ties, and explanations.

        Raises:
            TypeError: If ``hypotheses`` is a single hypothesis, a string, or
                not an iterable of :class:`RootCauseHypothesis` instances.
            DuplicateHypothesisError: If two supplied hypotheses share the
                same exact case-sensitive identifier.
        """
        if isinstance(hypotheses, (RootCauseHypothesis, str, bytes, bytearray)):
            raise TypeError(
                "hypotheses must be an iterable of RootCauseHypothesis "
                f"instances, not a single {type(hypotheses).__name__}"
            )
        try:
            iterator = iter(hypotheses)
        except TypeError:
            raise TypeError(
                "hypotheses must be an iterable of RootCauseHypothesis "
                f"instances, got {type(hypotheses).__name__}"
            ) from None

        validated: list[RootCauseHypothesis] = []
        seen_ids: set[str] = set()
        for index, hypothesis in enumerate(iterator):
            if not isinstance(hypothesis, RootCauseHypothesis):
                raise TypeError(
                    f"hypotheses[{index}] must be a RootCauseHypothesis, "
                    f"got {type(hypothesis).__name__}"
                )
            if hypothesis.hypothesis_id in seen_ids:
                raise DuplicateHypothesisError(
                    "duplicate hypothesis_id: "
                    f"{hypothesis.hypothesis_id!r}"
                )
            seen_ids.add(hypothesis.hypothesis_id)
            validated.append(hypothesis)

        validated.sort(key=lambda hypothesis: hypothesis.hypothesis_id)
        assessments = tuple(
            _assess_hypothesis(hypothesis) for hypothesis in validated
        )
        rankings, ranking_status, leader_ids = _rank_assessments(assessments)
        return ReasoningResult(
            assessments=assessments,
            rankings=rankings,
            ranking_status=ranking_status,
            leader_ids=leader_ids,
            methodology=REASONING_METHODOLOGY,
        )
