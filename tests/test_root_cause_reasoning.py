"""Tests for the Sprint 10 deterministic root-cause reasoning engine."""

from __future__ import annotations

from dataclasses import FrozenInstanceError, replace

import pytest

from fuckkit import (
    REASONING_METHODOLOGY,
    DuplicateHypothesisError,
    Evidence,
    EvidenceContribution,
    EvidenceRole,
    EvidenceType,
    HypothesisAssessment,
    HypothesisEvidence,
    HypothesisRanking,
    HypothesisStatus,
    InvalidReasoningInputError,
    InvalidReasoningResultError,
    RankingStatus,
    ReasoningResult,
    ReasoningStatus,
    RootCauseError,
    RootCauseHypothesis,
    RootCauseReasoner,
    RootCauseValidationError,
)


def _evidence(
    evidence_id: str = "ev-1",
    *,
    evidence_type: str | EvidenceType = EvidenceType.OBSERVATION,
    content: str | None = None,
    source: str = "test fixture",
) -> Evidence:
    return Evidence(
        evidence_id=evidence_id,
        evidence_type=evidence_type,
        content=(
            content
            if content is not None
            else f"Observed condition for {evidence_id}"
        ),
        source=source,
    )


def _link(
    evidence: Evidence,
    role: EvidenceRole = EvidenceRole.SUPPORTS,
) -> HypothesisEvidence:
    return HypothesisEvidence(evidence=evidence, role=role)


def _hypothesis(
    hypothesis_id: str = "hyp-1",
    roles: tuple[EvidenceRole, ...] = (),
    *,
    evidence_ids: tuple[str, ...] | None = None,
    description: str | None = None,
    category: str | None = None,
    status: HypothesisStatus = HypothesisStatus.UNASSESSED,
    rationale: str | None = None,
) -> RootCauseHypothesis:
    links = []
    for index, role in enumerate(roles):
        evidence_id = (
            evidence_ids[index]
            if evidence_ids is not None
            else f"{hypothesis_id}-ev-{index}"
        )
        links.append(_link(_evidence(evidence_id), role))
    return RootCauseHypothesis(
        hypothesis_id=hypothesis_id,
        description=(
            description
            if description is not None
            else f"Candidate cause {hypothesis_id}"
        ),
        category=category,
        status=status,
        evidence=tuple(links),
        rationale=rationale,
    )


def _evaluate(*hypotheses: RootCauseHypothesis) -> ReasoningResult:
    return RootCauseReasoner().evaluate(hypotheses)


def _assessment(hypothesis: RootCauseHypothesis) -> HypothesisAssessment:
    return _evaluate(hypothesis).assessment_for(hypothesis.hypothesis_id)


# ---------------------------------------------------------------------------
# Enumerations and methodology identity
# ---------------------------------------------------------------------------


def test_reasoning_status_values_are_distinct_and_exclude_certainty() -> None:
    assert tuple(status.value for status in ReasoningStatus) == (
        "supported_by_evidence",
        "contradicted_by_evidence",
        "insufficient_evidence",
        "conflicting_evidence",
    )
    for name in ("UNASSESSED", "CONFIRMED", "PROVEN", "REJECTED"):
        assert not hasattr(ReasoningStatus, name)
    assert ReasoningStatus is not HypothesisStatus
    assert not issubclass(ReasoningStatus, HypothesisStatus)
    assert not issubclass(HypothesisStatus, ReasoningStatus)
    assert all(
        not isinstance(status, ReasoningStatus)
        for status in HypothesisStatus
    )
    assert all(
        not isinstance(status, HypothesisStatus)
        for status in ReasoningStatus
    )
    assert (
        ReasoningStatus.SUPPORTED_BY_EVIDENCE
        != HypothesisStatus.SUPPORTED.value
    )
    assert (
        ReasoningStatus.CONTRADICTED_BY_EVIDENCE
        != HypothesisStatus.CONTRADICTED.value
    )


def test_ranking_status_values() -> None:
    assert tuple(status.value for status in RankingStatus) == (
        "no_hypotheses",
        "unique_leader",
        "tied_leaders",
    )


def test_methodology_constant_and_reasoner_property() -> None:
    assert REASONING_METHODOLOGY == "unit_evidence_balance_v1"
    reasoner = RootCauseReasoner()
    assert reasoner.methodology == REASONING_METHODOLOGY
    assert RootCauseReasoner().methodology == REASONING_METHODOLOGY


# ---------------------------------------------------------------------------
# EvidenceContribution
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("role", "expected_value", "expected_action"),
    [
        (EvidenceRole.SUPPORTS, 1, "supports hypothesis"),
        (EvidenceRole.CONTRADICTS, -1, "contradicts hypothesis"),
        (EvidenceRole.CONTEXTUAL, 0, "is contextual for hypothesis"),
    ],
)
def test_evidence_contribution_unit_mapping_and_explanation(
    role: EvidenceRole,
    expected_value: int,
    expected_action: str,
) -> None:
    evidence = _evidence("ev-role", evidence_type="custom_kind")
    contribution = EvidenceContribution(
        hypothesis_id="hyp-1",
        evidence=evidence,
        role=role,
        position=2,
        contribution=expected_value,
    )

    assert contribution.hypothesis_id == "hyp-1"
    assert contribution.evidence is evidence
    assert contribution.evidence_id == "ev-role"
    assert contribution.evidence_type == "custom_kind"
    assert contribution.role is role
    assert contribution.position == 2
    assert contribution.contribution == expected_value
    explanation = contribution.explanation
    assert expected_action in explanation
    assert "'hyp-1'" in explanation
    assert "'ev-role'" in explanation
    assert "'custom_kind'" in explanation
    if role is EvidenceRole.CONTEXTUAL:
        assert "excluded from the comparative score" in explanation
    else:
        assert "excluded from the comparative score" not in explanation


def test_evidence_contribution_normalizes_hypothesis_id() -> None:
    contribution = EvidenceContribution(
        hypothesis_id="  hyp-1  ",
        evidence=_evidence(),
        role=EvidenceRole.SUPPORTS,
        position=0,
        contribution=1,
    )

    assert contribution.hypothesis_id == "hyp-1"


def test_evidence_contribution_is_immutable_hashable_and_value_equal() -> None:
    first = EvidenceContribution(
        hypothesis_id="hyp-1",
        evidence=_evidence("ev-1", content="Same observation"),
        role=EvidenceRole.SUPPORTS,
        position=0,
        contribution=1,
    )
    second = EvidenceContribution(
        hypothesis_id="hyp-1",
        evidence=_evidence(" ev-1 ", content="  Same observation  "),
        role=EvidenceRole.SUPPORTS,
        position=0,
        contribution=1,
    )

    assert first == second
    assert hash(first) == hash(second)
    with pytest.raises(FrozenInstanceError):
        first.contribution = 0  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        first.evidence = _evidence("ev-2")  # type: ignore[misc]


@pytest.mark.parametrize(
    ("overrides", "expected_error"),
    [
        ({"hypothesis_id": 123}, TypeError),
        ({"hypothesis_id": ""}, InvalidReasoningResultError),
        ({"hypothesis_id": "   "}, InvalidReasoningResultError),
        ({"evidence": "not-evidence"}, TypeError),
        ({"role": "supports"}, TypeError),
        ({"role": None}, TypeError),
        ({"role": EvidenceRole.CONTRADICTS}, InvalidReasoningResultError),
        ({"position": -1}, InvalidReasoningResultError),
        ({"position": True}, TypeError),
        ({"position": 1.0}, TypeError),
        ({"position": "0"}, TypeError),
        ({"contribution": 0}, InvalidReasoningResultError),
        ({"contribution": -1}, InvalidReasoningResultError),
        ({"contribution": True}, TypeError),
        ({"contribution": 1.0}, TypeError),
        ({"contribution": "1"}, TypeError),
    ],
)
def test_evidence_contribution_rejects_invalid_fields(
    overrides: dict[str, object],
    expected_error: type[Exception],
) -> None:
    arguments: dict[str, object] = {
        "hypothesis_id": "hyp-1",
        "evidence": _evidence(),
        "role": EvidenceRole.SUPPORTS,
        "position": 0,
        "contribution": 1,
    }
    arguments.update(overrides)

    with pytest.raises(expected_error):
        EvidenceContribution(**arguments)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# HypothesisAssessment
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    (
        "roles",
        "expected_status",
        "expected_score",
        "support_indices",
        "contradict_indices",
        "context_indices",
    ),
    [
        (
            (),
            ReasoningStatus.INSUFFICIENT_EVIDENCE,
            0,
            (),
            (),
            (),
        ),
        (
            (EvidenceRole.CONTEXTUAL,),
            ReasoningStatus.INSUFFICIENT_EVIDENCE,
            0,
            (),
            (),
            (0,),
        ),
        (
            (EvidenceRole.SUPPORTS,),
            ReasoningStatus.SUPPORTED_BY_EVIDENCE,
            1,
            (0,),
            (),
            (),
        ),
        (
            (EvidenceRole.SUPPORTS, EvidenceRole.SUPPORTS),
            ReasoningStatus.SUPPORTED_BY_EVIDENCE,
            2,
            (0, 1),
            (),
            (),
        ),
        (
            (EvidenceRole.CONTRADICTS,),
            ReasoningStatus.CONTRADICTED_BY_EVIDENCE,
            -1,
            (),
            (0,),
            (),
        ),
        (
            (EvidenceRole.CONTRADICTS, EvidenceRole.CONTRADICTS),
            ReasoningStatus.CONTRADICTED_BY_EVIDENCE,
            -2,
            (),
            (0, 1),
            (),
        ),
        (
            (
                EvidenceRole.CONTEXTUAL,
                EvidenceRole.SUPPORTS,
                EvidenceRole.CONTRADICTS,
            ),
            ReasoningStatus.CONFLICTING_EVIDENCE,
            0,
            (1,),
            (2,),
            (0,),
        ),
    ],
)
def test_hypothesis_assessment_for_evidence_profiles(
    roles: tuple[EvidenceRole, ...],
    expected_status: ReasoningStatus,
    expected_score: int,
    support_indices: tuple[int, ...],
    contradict_indices: tuple[int, ...],
    context_indices: tuple[int, ...],
) -> None:
    hypothesis = _hypothesis("hyp-1", roles)
    assessment = _assessment(hypothesis)
    all_ids = tuple(f"hyp-1-ev-{index}" for index in range(len(roles)))

    assert assessment.hypothesis is hypothesis
    assert assessment.hypothesis_id == "hyp-1"
    assert assessment.status is expected_status
    assert assessment.comparative_score == expected_score
    assert tuple(item.evidence_id for item in assessment.contributions) == all_ids
    assert [item.position for item in assessment.contributions] == list(
        range(len(roles))
    )
    assert assessment.supporting_evidence_ids == tuple(
        all_ids[index] for index in support_indices
    )
    assert assessment.contradicting_evidence_ids == tuple(
        all_ids[index] for index in contradict_indices
    )
    assert assessment.contextual_evidence_ids == tuple(
        all_ids[index] for index in context_indices
    )
    assert len(assessment.supporting_contributions) == len(support_indices)
    assert len(assessment.contradicting_contributions) == len(
        contradict_indices
    )
    assert len(assessment.contextual_contributions) == len(context_indices)
    assert expected_status.value in assessment.explanation
    assert "not probabilities" in assessment.explanation


def test_hypothesis_assessment_explanation_is_grounded_in_actual_evidence() -> None:
    hypothesis = RootCauseHypothesis(
        hypothesis_id="hyp-explain",
        description="Pump seal failure",
        evidence=(
            _link(
                _evidence(
                    "ev-support",
                    content="SECRET_SUPPORT_CONTENT_NEVER_IN_EXPLANATION",
                ),
                EvidenceRole.SUPPORTS,
            ),
            _link(
                _evidence(
                    "ev-context",
                    content="SECRET_CONTEXT_CONTENT_NEVER_IN_EXPLANATION",
                ),
                EvidenceRole.CONTEXTUAL,
            ),
            _link(
                _evidence(
                    "ev-contradict",
                    content="SECRET_CONTRADICTION_NEVER_IN_EXPLANATION",
                ),
                EvidenceRole.CONTRADICTS,
            ),
        ),
    )
    assessment = _assessment(hypothesis)
    explanation = assessment.explanation

    assert "Hypothesis 'hyp-explain' assessed as 'conflicting_evidence'" in explanation
    assert "supporting evidence (1): 'ev-support'" in explanation
    assert "contradicting evidence (1): 'ev-contradict'" in explanation
    assert (
        "contextual evidence (1, excluded from score): 'ev-context'"
        in explanation
    )
    assert "comparative score 0" in explanation
    assert "conflict is unresolved" in explanation
    assert "SECRET_" not in explanation
    assert "ev-absent" not in explanation


def test_hypothesis_assessment_is_immutable_hashable_and_value_equal() -> None:
    first_hypothesis = _hypothesis(
        "hyp-1", (EvidenceRole.SUPPORTS, EvidenceRole.CONTEXTUAL)
    )
    second_hypothesis = _hypothesis(
        "hyp-1", (EvidenceRole.SUPPORTS, EvidenceRole.CONTEXTUAL)
    )
    first = _assessment(first_hypothesis)
    second = _assessment(second_hypothesis)

    assert first_hypothesis == second_hypothesis
    assert first == second
    assert hash(first) == hash(second)
    with pytest.raises(FrozenInstanceError):
        first.comparative_score = 99  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        first.status = ReasoningStatus.INSUFFICIENT_EVIDENCE  # type: ignore[misc]
    with pytest.raises((AttributeError, TypeError)):
        first.contributions.append(first.contributions[0])  # type: ignore[attr-defined]


@pytest.mark.parametrize(
    ("field_name", "value"),
    [
        ("hypothesis", _evidence()),
        ("hypothesis", None),
        ("status", HypothesisStatus.SUPPORTED),
        ("status", HypothesisStatus.CONFLICTING_EVIDENCE),
        ("status", "supported_by_evidence"),
        ("status", None),
        ("contributions", []),
        ("contributions", "not-a-tuple"),
        ("contributions", (_evidence(),)),
        ("comparative_score", True),
        ("comparative_score", 1.0),
        ("comparative_score", "1"),
    ],
)
def test_hypothesis_assessment_rejects_wrong_types(
    field_name: str, value: object
) -> None:
    hypothesis = _hypothesis("hyp-1", (EvidenceRole.SUPPORTS,))
    valid = _assessment(hypothesis)
    arguments: dict[str, object] = {
        "hypothesis": valid.hypothesis,
        "status": valid.status,
        "contributions": valid.contributions,
        "comparative_score": valid.comparative_score,
    }
    arguments[field_name] = value

    with pytest.raises(TypeError):
        HypothesisAssessment(**arguments)  # type: ignore[arg-type]


def test_hypothesis_assessment_rejects_missing_or_wrong_contributions() -> None:
    hypothesis = _hypothesis(
        "hyp-1",
        (EvidenceRole.SUPPORTS, EvidenceRole.CONTRADICTS),
        evidence_ids=("ev-s", "ev-c"),
    )
    assessment = _assessment(hypothesis)
    support, contradiction = assessment.contributions

    with pytest.raises(
        InvalidReasoningResultError, match="exactly one item per"
    ):
        replace(assessment, contributions=(support,))
    with pytest.raises(
        InvalidReasoningResultError, match="exactly one item per"
    ):
        replace(
            assessment,
            contributions=(support, contradiction, contradiction),
        )
    with pytest.raises(
        InvalidReasoningResultError, match="positions must match"
    ):
        replace(assessment, contributions=(contradiction, support))

    wrong_hypothesis_id = EvidenceContribution(
        hypothesis_id="hyp-other",
        evidence=support.evidence,
        role=EvidenceRole.SUPPORTS,
        position=0,
        contribution=1,
    )
    with pytest.raises(
        InvalidReasoningResultError, match="hypothesis_id must match"
    ):
        replace(assessment, contributions=(wrong_hypothesis_id, contradiction))

    wrong_evidence_id = EvidenceContribution(
        hypothesis_id="hyp-1",
        evidence=_evidence("ev-other"),
        role=EvidenceRole.SUPPORTS,
        position=0,
        contribution=1,
    )
    with pytest.raises(
        InvalidReasoningResultError, match="evidence_id must match"
    ):
        replace(assessment, contributions=(wrong_evidence_id, contradiction))

    same_id_different_evidence = EvidenceContribution(
        hypothesis_id="hyp-1",
        evidence=_evidence("ev-s", content="Different observation"),
        role=EvidenceRole.SUPPORTS,
        position=0,
        contribution=1,
    )
    with pytest.raises(
        InvalidReasoningResultError, match="evidence must equal"
    ):
        replace(
            assessment,
            contributions=(same_id_different_evidence, contradiction),
        )

    wrong_role = EvidenceContribution(
        hypothesis_id="hyp-1",
        evidence=support.evidence,
        role=EvidenceRole.CONTRADICTS,
        position=0,
        contribution=-1,
    )
    with pytest.raises(
        InvalidReasoningResultError, match="role must match"
    ):
        replace(assessment, contributions=(wrong_role, contradiction))


def test_hypothesis_assessment_rejects_wrong_score_or_status() -> None:
    hypothesis = _hypothesis("hyp-1", (EvidenceRole.SUPPORTS,))
    assessment = _assessment(hypothesis)

    with pytest.raises(
        InvalidReasoningResultError, match="comparative_score must equal"
    ):
        replace(assessment, comparative_score=2)
    with pytest.raises(
        InvalidReasoningResultError, match="status must be"
    ):
        replace(
            assessment,
            status=ReasoningStatus.INSUFFICIENT_EVIDENCE,
        )
    with pytest.raises(
        InvalidReasoningResultError, match="status must be"
    ):
        replace(
            assessment,
            status=ReasoningStatus.CONFLICTING_EVIDENCE,
        )


# ---------------------------------------------------------------------------
# HypothesisRanking and ReasoningResult validation/immutability
# ---------------------------------------------------------------------------


def test_hypothesis_ranking_model_validation_and_immutability() -> None:
    ranking = HypothesisRanking(
        hypothesis_id="  hyp-1  ",
        rank=1,
        comparative_score=-2,
        status=ReasoningStatus.CONTRADICTED_BY_EVIDENCE,
        tied=False,
    )

    assert ranking.hypothesis_id == "hyp-1"
    assert ranking.rank == 1
    assert ranking.comparative_score == -2
    assert ranking.status is ReasoningStatus.CONTRADICTED_BY_EVIDENCE
    assert ranking.tied is False
    with pytest.raises(FrozenInstanceError):
        ranking.rank = 2  # type: ignore[misc]

    invalid_arguments: list[tuple[dict[str, object], type[Exception]]] = [
        ({"hypothesis_id": 123}, TypeError),
        ({"hypothesis_id": ""}, InvalidReasoningResultError),
        ({"rank": 0}, InvalidReasoningResultError),
        ({"rank": -1}, InvalidReasoningResultError),
        ({"rank": True}, TypeError),
        ({"rank": 1.0}, TypeError),
        ({"comparative_score": True}, TypeError),
        ({"comparative_score": 1.5}, TypeError),
        ({"status": HypothesisStatus.SUPPORTED}, TypeError),
        ({"status": "supported_by_evidence"}, TypeError),
        ({"tied": 1}, TypeError),
        ({"tied": "yes"}, TypeError),
    ]
    for overrides, expected_error in invalid_arguments:
        base: dict[str, object] = {
            "hypothesis_id": "hyp-1",
            "rank": 1,
            "comparative_score": 1,
            "status": ReasoningStatus.SUPPORTED_BY_EVIDENCE,
            "tied": False,
        }
        base.update(overrides)
        with pytest.raises(expected_error):
            HypothesisRanking(**base)  # type: ignore[arg-type]


def test_reasoning_result_immutability_lookups_and_value_semantics() -> None:
    hypothesis = _hypothesis("hyp-1", (EvidenceRole.SUPPORTS,))
    first = _evaluate(hypothesis)
    second = _evaluate(hypothesis)
    assessment = first.assessments[0]
    ranking = first.rankings[0]

    assert first == second
    assert hash(first) == hash(second)
    assert first.explanation == second.explanation
    assert first.assessment_for("hyp-1") is assessment
    assert first.ranking_for("hyp-1") is ranking
    with pytest.raises(KeyError):
        first.assessment_for("missing")
    with pytest.raises(KeyError):
        first.ranking_for("missing")
    assert first.leader is assessment
    assert first.is_tied is False
    assert first.hypothesis_count == 1
    with pytest.raises(FrozenInstanceError):
        first.ranking_status = RankingStatus.NO_HYPOTHESES  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        first.assessments = ()  # type: ignore[misc]
    with pytest.raises((AttributeError, TypeError)):
        first.rankings.append(ranking)  # type: ignore[attr-defined]
    assert replace(first) == first


def test_reasoning_result_rejects_wrong_field_types() -> None:
    result = _evaluate(_hypothesis("hyp-1", (EvidenceRole.SUPPORTS,)))
    assessment = result.assessments[0]
    ranking = result.rankings[0]
    base: dict[str, object] = {
        "assessments": result.assessments,
        "rankings": result.rankings,
        "ranking_status": result.ranking_status,
        "leader_ids": result.leader_ids,
        "methodology": result.methodology,
    }

    invalid_values: list[tuple[str, object]] = [
        ("assessments", []),
        ("assessments", "not-a-tuple"),
        ("assessments", (assessment, "not-an-assessment")),
        ("rankings", []),
        ("rankings", "not-a-tuple"),
        ("rankings", (ranking, "not-a-ranking")),
        ("ranking_status", "unique_leader"),
        ("ranking_status", None),
        ("leader_ids", ["hyp-1"]),
        ("leader_ids", ("hyp-1", 1)),
        ("methodology", 123),
    ]
    for field_name, value in invalid_values:
        arguments = dict(base)
        arguments[field_name] = value
        with pytest.raises(TypeError):
            ReasoningResult(**arguments)  # type: ignore[arg-type]


def test_reasoning_result_rejects_inconsistent_assessments_and_rankings() -> None:
    result = _evaluate(
        _hypothesis("hyp-1", (EvidenceRole.SUPPORTS,)),
        _hypothesis("hyp-2", (EvidenceRole.CONTRADICTS,)),
    )
    first, second = result.assessments
    first_rank, second_rank = result.rankings

    with pytest.raises(
        InvalidReasoningResultError, match="duplicate hypothesis IDs"
    ):
        replace(result, assessments=(first, first))
    with pytest.raises(
        InvalidReasoningResultError, match="ascending hypothesis_id"
    ):
        replace(result, assessments=(second, first))
    with pytest.raises(
        InvalidReasoningResultError, match="rankings must match"
    ):
        replace(result, rankings=(second_rank, first_rank))
    with pytest.raises(
        InvalidReasoningResultError, match="rankings must match"
    ):
        replace(
            result,
            rankings=(replace(first_rank, rank=2), second_rank),
        )
    with pytest.raises(
        InvalidReasoningResultError, match="rankings must match"
    ):
        replace(
            result,
            rankings=(replace(first_rank, comparative_score=9), second_rank),
        )
    with pytest.raises(
        InvalidReasoningResultError, match="rankings must match"
    ):
        replace(
            result,
            rankings=(
                replace(
                    first_rank,
                    status=ReasoningStatus.CONFLICTING_EVIDENCE,
                ),
                second_rank,
            ),
        )
    with pytest.raises(
        InvalidReasoningResultError, match="rankings must match"
    ):
        replace(
            result,
            rankings=(replace(first_rank, tied=True), second_rank),
        )
    with pytest.raises(
        InvalidReasoningResultError, match="rankings must match"
    ):
        replace(result, rankings=(first_rank,))
    with pytest.raises(
        InvalidReasoningResultError, match="ranking_status must be"
    ):
        replace(result, ranking_status=RankingStatus.TIED_LEADERS)
    with pytest.raises(
        InvalidReasoningResultError, match="leader_ids must contain"
    ):
        replace(result, leader_ids=("hyp-2",))
    with pytest.raises(
        InvalidReasoningResultError, match="methodology must be"
    ):
        replace(result, methodology="another_method")


def test_reasoning_result_empty_state_must_be_explicit_and_consistent() -> None:
    result = _evaluate()

    assert replace(result) == result
    with pytest.raises(
        InvalidReasoningResultError, match="ranking_status must be"
    ):
        replace(result, ranking_status=RankingStatus.UNIQUE_LEADER)
    with pytest.raises(
        InvalidReasoningResultError, match="leader_ids must contain"
    ):
        replace(result, leader_ids=("hyp-1",))
    with pytest.raises(
        InvalidReasoningResultError, match="rankings must match"
    ):
        replace(
            result,
            rankings=(
                HypothesisRanking(
                    hypothesis_id="hyp-1",
                    rank=1,
                    comparative_score=0,
                    status=ReasoningStatus.INSUFFICIENT_EVIDENCE,
                    tied=False,
                ),
            ),
        )


def test_reasoning_result_tie_leader_ids_must_be_canonical() -> None:
    result = _evaluate(
        _hypothesis("hyp-b", (EvidenceRole.SUPPORTS,)),
        _hypothesis("hyp-a", (EvidenceRole.SUPPORTS,)),
    )

    assert result.leader_ids == ("hyp-a", "hyp-b")
    with pytest.raises(
        InvalidReasoningResultError, match="leader_ids must contain"
    ):
        replace(result, leader_ids=("hyp-b", "hyp-a"))
    with pytest.raises(
        InvalidReasoningResultError, match="leader_ids must contain"
    ):
        replace(result, leader_ids=("hyp-a",))


# ---------------------------------------------------------------------------
# Engine edge cases, contributions, and methodologies
# ---------------------------------------------------------------------------


def test_no_hypotheses_produces_explicit_empty_result() -> None:
    reasoner = RootCauseReasoner()
    results = (
        reasoner.evaluate(()),
        reasoner.evaluate([]),
        reasoner.evaluate(hypothesis for hypothesis in ()),
    )

    for result in results:
        assert result.assessments == ()
        assert result.rankings == ()
        assert result.hypothesis_count == 0
        assert result.ranking_status is RankingStatus.NO_HYPOTHESES
        assert result.leader_ids == ()
        assert result.leader is None
        assert result.is_tied is False
        assert result.methodology == REASONING_METHODOLOGY
        assert "No hypotheses were supplied" in result.explanation
        assert "ranking" in result.explanation
        with pytest.raises(KeyError):
            result.assessment_for("hyp-1")
        with pytest.raises(KeyError):
            result.ranking_for("hyp-1")
    assert results[0] == results[1] == results[2]
    assert len({hash(result) for result in results}) == 1


def test_single_hypothesis_without_evidence_is_insufficient_but_ranked() -> None:
    hypothesis = _hypothesis("hyp-only")
    result = _evaluate(hypothesis)
    assessment = result.assessments[0]
    ranking = result.rankings[0]

    assert assessment.status is ReasoningStatus.INSUFFICIENT_EVIDENCE
    assert assessment.comparative_score == 0
    assert assessment.contributions == ()
    assert assessment.supporting_evidence_ids == ()
    assert assessment.contradicting_evidence_ids == ()
    assert assessment.contextual_evidence_ids == ()
    assert "No supporting or contradicting evidence is present." in assessment.explanation
    assert ranking.hypothesis_id == "hyp-only"
    assert ranking.rank == 1
    assert ranking.tied is False
    assert result.ranking_status is RankingStatus.UNIQUE_LEADER
    assert result.leader_ids == ("hyp-only",)
    assert result.leader is assessment
    assert "assessment 'insufficient_evidence'" in result.explanation


def test_contextual_evidence_never_increases_or_decreases_score() -> None:
    simple = _hypothesis("hyp-simple", (EvidenceRole.SUPPORTS,))
    with_context = _hypothesis(
        "hyp-with-context",
        (
            EvidenceRole.SUPPORTS,
            EvidenceRole.CONTEXTUAL,
            EvidenceRole.CONTEXTUAL,
        ),
    )
    result = _evaluate(simple, with_context)
    simple_assessment = result.assessment_for("hyp-simple")
    context_assessment = result.assessment_for("hyp-with-context")

    assert simple_assessment.comparative_score == 1
    assert context_assessment.comparative_score == 1
    assert simple_assessment.status is ReasoningStatus.SUPPORTED_BY_EVIDENCE
    assert context_assessment.status is ReasoningStatus.SUPPORTED_BY_EVIDENCE
    assert context_assessment.contextual_evidence_ids == (
        "hyp-with-context-ev-1",
        "hyp-with-context-ev-2",
    )
    assert all(
        item.contribution == 0
        for item in context_assessment.contextual_contributions
    )
    assert result.ranking_status is RankingStatus.TIED_LEADERS
    assert result.leader_ids == ("hyp-simple", "hyp-with-context")
    assert all(ranking.rank == 1 for ranking in result.rankings)
    assert all(ranking.tied for ranking in result.rankings)


def test_supporting_evidence_is_not_treated_as_confirmation() -> None:
    result = _evaluate(
        _hypothesis("hyp-1", (EvidenceRole.SUPPORTS, EvidenceRole.SUPPORTS))
    )
    assessment = result.assessments[0]

    assert assessment.status is ReasoningStatus.SUPPORTED_BY_EVIDENCE
    assert assessment.comparative_score == 2
    assert "does not prove" in assessment.explanation
    assert "not probabilities" in assessment.explanation
    assert "not a probability" in result.explanation
    assert "proof of causation" in result.explanation


def test_conflicting_evidence_remains_explicit_and_unresolved() -> None:
    result = _evaluate(
        _hypothesis(
            "hyp-conflict",
            (EvidenceRole.SUPPORTS, EvidenceRole.CONTRADICTS),
        )
    )
    assessment = result.assessments[0]
    ranking = result.rankings[0]

    assert assessment.status is ReasoningStatus.CONFLICTING_EVIDENCE
    assert assessment.comparative_score == 0
    assert assessment.supporting_evidence_ids == ("hyp-conflict-ev-0",)
    assert assessment.contradicting_evidence_ids == ("hyp-conflict-ev-1",)
    assert ranking.status is ReasoningStatus.CONFLICTING_EVIDENCE
    assert "conflict is unresolved" in assessment.explanation


def test_ranking_order_and_competition_ranks() -> None:
    hypotheses = (
        _hypothesis(
            "alpha",
            (
                EvidenceRole.SUPPORTS,
                EvidenceRole.SUPPORTS,
                EvidenceRole.SUPPORTS,
            ),
        ),
        _hypothesis(
            "beta",
            (EvidenceRole.CONTEXTUAL, EvidenceRole.SUPPORTS),
        ),
        _hypothesis(
            "gamma",
            (
                EvidenceRole.SUPPORTS,
                EvidenceRole.SUPPORTS,
                EvidenceRole.CONTRADICTS,
                EvidenceRole.CONTEXTUAL,
            ),
        ),
        _hypothesis(
            "delta",
            (EvidenceRole.CONTEXTUAL, EvidenceRole.CONTRADICTS),
        ),
        _hypothesis(
            "epsilon",
            (EvidenceRole.SUPPORTS, EvidenceRole.CONTRADICTS),
        ),
    )
    result = _evaluate(*hypotheses)

    assert tuple(item.hypothesis_id for item in result.assessments) == (
        "alpha",
        "beta",
        "delta",
        "epsilon",
        "gamma",
    )
    assert tuple(
        (
            item.hypothesis_id,
            item.rank,
            item.comparative_score,
            item.tied,
            item.status,
        )
        for item in result.rankings
    ) == (
        ("alpha", 1, 3, False, ReasoningStatus.SUPPORTED_BY_EVIDENCE),
        ("beta", 2, 1, True, ReasoningStatus.SUPPORTED_BY_EVIDENCE),
        ("gamma", 2, 1, True, ReasoningStatus.CONFLICTING_EVIDENCE),
        ("epsilon", 4, 0, False, ReasoningStatus.CONFLICTING_EVIDENCE),
        ("delta", 5, -1, False, ReasoningStatus.CONTRADICTED_BY_EVIDENCE),
    )
    assert result.ranking_status is RankingStatus.UNIQUE_LEADER
    assert result.leader_ids == ("alpha",)
    assert result.is_tied is False
    assert result.leader is result.assessment_for("alpha")
    assert "rank 1: 'alpha' (comparative score +3)" in result.explanation
    assert "rank 2 (tied): 'beta', 'gamma' (comparative score +1)" in result.explanation
    assert "rank 4: 'epsilon' (comparative score 0)" in result.explanation
    assert "rank 5: 'delta' (comparative score -1)" in result.explanation


def test_equal_top_scores_tie_even_with_different_evidence_profiles() -> None:
    first = _hypothesis(
        "hyp-a",
        (EvidenceRole.SUPPORTS, EvidenceRole.SUPPORTS),
    )
    second = _hypothesis(
        "hyp-b",
        (
            EvidenceRole.SUPPORTS,
            EvidenceRole.SUPPORTS,
            EvidenceRole.SUPPORTS,
            EvidenceRole.CONTRADICTS,
        ),
    )
    result = _evaluate(second, first)

    assert result.assessment_for("hyp-a").comparative_score == 2
    assert result.assessment_for("hyp-a").status is (
        ReasoningStatus.SUPPORTED_BY_EVIDENCE
    )
    assert result.assessment_for("hyp-b").comparative_score == 2
    assert result.assessment_for("hyp-b").status is (
        ReasoningStatus.CONFLICTING_EVIDENCE
    )
    assert result.ranking_status is RankingStatus.TIED_LEADERS
    assert result.is_tied is True
    assert result.leader is None
    assert result.leader_ids == ("hyp-a", "hyp-b")
    assert tuple(
        (item.hypothesis_id, item.rank, item.tied) for item in result.rankings
    ) == (("hyp-a", 1, True), ("hyp-b", 1, True))
    assert "Top rank is tied among 'hyp-a', 'hyp-b' at comparative score +2" in result.explanation
    assert "tie is unresolved" in result.explanation
    assert "no preference is inferred" in result.explanation


def test_all_zero_score_hypotheses_are_tied_as_insufficient() -> None:
    result = _evaluate(
        _hypothesis("hyp-empty"),
        _hypothesis("hyp-context", (EvidenceRole.CONTEXTUAL,)),
        _hypothesis(
            "hyp-context-many",
            (EvidenceRole.CONTEXTUAL, EvidenceRole.CONTEXTUAL),
        ),
    )

    assert result.ranking_status is RankingStatus.TIED_LEADERS
    assert result.leader_ids == (
        "hyp-context",
        "hyp-context-many",
        "hyp-empty",
    )
    assert all(item.rank == 1 and item.tied for item in result.rankings)
    assert all(
        assessment.status is ReasoningStatus.INSUFFICIENT_EVIDENCE
        for assessment in result.assessments
    )
    assert all(
        assessment.comparative_score == 0
        for assessment in result.assessments
    )


def test_insufficient_hypothesis_can_rank_above_contradicted_hypothesis() -> None:
    result = _evaluate(
        _hypothesis("hyp-empty"),
        _hypothesis("hyp-contradicted", (EvidenceRole.CONTRADICTS,)),
    )

    assert result.ranking_status is RankingStatus.UNIQUE_LEADER
    assert result.leader_ids == ("hyp-empty",)
    assert result.leader is not None
    assert result.leader.status is ReasoningStatus.INSUFFICIENT_EVIDENCE
    assert result.leader.comparative_score == 0
    assert result.ranking_for("hyp-empty").rank == 1
    assert result.ranking_for("hyp-contradicted").rank == 2
    assert "assessment 'insufficient_evidence'" in result.explanation


def test_negative_scores_rank_without_clamping_and_can_tie() -> None:
    result = _evaluate(
        _hypothesis("hyp-one", (EvidenceRole.CONTRADICTS,)),
        _hypothesis("hyp-two", (EvidenceRole.CONTRADICTS, EvidenceRole.CONTRADICTS)),
        _hypothesis(
            "hyp-three",
            (
                EvidenceRole.CONTRADICTS,
                EvidenceRole.CONTRADICTS,
                EvidenceRole.CONTRADICTS,
                EvidenceRole.SUPPORTS,
            ),
        ),
    )

    assert tuple(
        (item.hypothesis_id, item.rank, item.comparative_score, item.tied)
        for item in result.rankings
    ) == (
        ("hyp-one", 1, -1, False),
        ("hyp-three", 2, -2, True),
        ("hyp-two", 2, -2, True),
    )
    assert result.ranking_status is RankingStatus.UNIQUE_LEADER
    assert result.leader_ids == ("hyp-one",)
    assert result.assessment_for("hyp-three").status is (
        ReasoningStatus.CONFLICTING_EVIDENCE
    )
    assert result.assessment_for("hyp-two").status is (
        ReasoningStatus.CONTRADICTED_BY_EVIDENCE
    )
    assert "comparative score -2" in result.explanation


def test_rankings_preserve_association_order_for_evidence_references() -> None:
    hypothesis = _hypothesis(
        "hyp-order",
        (
            EvidenceRole.CONTEXTUAL,
            EvidenceRole.SUPPORTS,
            EvidenceRole.CONTRADICTS,
            EvidenceRole.SUPPORTS,
        ),
        evidence_ids=("ev-context", "ev-s1", "ev-c", "ev-s2"),
    )
    assessment = _assessment(hypothesis)

    assert tuple(
        (item.position, item.evidence_id, item.role, item.contribution)
        for item in assessment.contributions
    ) == (
        (0, "ev-context", EvidenceRole.CONTEXTUAL, 0),
        (1, "ev-s1", EvidenceRole.SUPPORTS, 1),
        (2, "ev-c", EvidenceRole.CONTRADICTS, -1),
        (3, "ev-s2", EvidenceRole.SUPPORTS, 1),
    )
    assert assessment.supporting_evidence_ids == ("ev-s1", "ev-s2")
    assert assessment.contradicting_evidence_ids == ("ev-c",)
    assert assessment.contextual_evidence_ids == ("ev-context",)
    assert assessment.comparative_score == 1


def test_reused_evidence_across_hypotheses_preserves_identity_and_roles() -> None:
    shared = _evidence("ev-shared", content="Shared observed fact")
    supporting = RootCauseHypothesis(
        hypothesis_id="hyp-support",
        description="Shared evidence supports this cause",
        evidence=(_link(shared, EvidenceRole.SUPPORTS),),
    )
    contradicting = RootCauseHypothesis(
        hypothesis_id="hyp-contradict",
        description="Shared evidence contradicts this cause",
        evidence=(_link(shared, EvidenceRole.CONTRADICTS),),
    )
    contextual = RootCauseHypothesis(
        hypothesis_id="hyp-context",
        description="Shared evidence is context for this cause",
        evidence=(_link(shared, EvidenceRole.CONTEXTUAL),),
    )
    result = _evaluate(contextual, supporting, contradicting)

    support_assessment = result.assessment_for("hyp-support")
    contradict_assessment = result.assessment_for("hyp-contradict")
    context_assessment = result.assessment_for("hyp-context")

    assert support_assessment.contributions[0].evidence is shared
    assert contradict_assessment.contributions[0].evidence is shared
    assert context_assessment.contributions[0].evidence is shared
    assert support_assessment.status is ReasoningStatus.SUPPORTED_BY_EVIDENCE
    assert contradict_assessment.status is (
        ReasoningStatus.CONTRADICTED_BY_EVIDENCE
    )
    assert context_assessment.status is ReasoningStatus.INSUFFICIENT_EVIDENCE
    assert support_assessment.comparative_score == 1
    assert contradict_assessment.comparative_score == -1
    assert context_assessment.comparative_score == 0
    assert result.ranking_status is RankingStatus.UNIQUE_LEADER
    assert result.leader_ids == ("hyp-support",)


def test_duplicate_evidence_ids_are_scoped_per_hypothesis_and_traceable() -> None:
    first_evidence = _evidence(
        "ev-duplicate-id",
        evidence_type=EvidenceType.LOG,
        content="Log observation with a duplicate identifier.",
        source="log source",
    )
    second_evidence = _evidence(
        "ev-duplicate-id",
        evidence_type="operator_note",
        content="Different observation sharing the same identifier.",
        source="operator source",
    )
    first = RootCauseHypothesis(
        hypothesis_id="hyp-first",
        description="First hypothesis",
        evidence=(_link(first_evidence, EvidenceRole.SUPPORTS),),
    )
    second = RootCauseHypothesis(
        hypothesis_id="hyp-second",
        description="Second hypothesis",
        evidence=(_link(second_evidence, EvidenceRole.CONTRADICTS),),
    )
    result = _evaluate(first, second)

    first_contribution = result.assessment_for("hyp-first").contributions[0]
    second_contribution = result.assessment_for("hyp-second").contributions[0]
    assert first_contribution.evidence_id == "ev-duplicate-id"
    assert second_contribution.evidence_id == "ev-duplicate-id"
    assert first_contribution.evidence is first_evidence
    assert second_contribution.evidence is second_evidence
    assert first_contribution.evidence != second_contribution.evidence
    assert first_contribution.explanation != second_contribution.explanation
    assert result.assessment_for("hyp-first").comparative_score == 1
    assert result.assessment_for("hyp-second").comparative_score == -1
    assert result.leader_ids == ("hyp-first",)


def test_custom_evidence_types_and_text_never_change_contribution_value() -> None:
    custom = _evidence(
        "ev-custom",
        evidence_type="  thermal_camera_reading  ",
        content="Text claims this contradicts the hypothesis, but role is authoritative.",
        source="thermal camera",
    )
    other = _evidence(
        "ev-other",
        evidence_type=EvidenceType.OTHER,
        content="Different text with different wording and length.",
        source="different source",
    )
    first = RootCauseHypothesis(
        hypothesis_id="hyp-custom",
        description="Custom evidence type cause",
        evidence=(_link(custom, EvidenceRole.SUPPORTS),),
        rationale="Arbitrary caller rationale that must not affect scoring.",
    )
    second = RootCauseHypothesis(
        hypothesis_id="hyp-other",
        description="Other evidence type cause",
        evidence=(_link(other, EvidenceRole.SUPPORTS),),
    )
    result = _evaluate(first, second)

    first_assessment = result.assessment_for("hyp-custom")
    second_assessment = result.assessment_for("hyp-other")
    assert first_assessment.contributions[0].evidence_type == "thermal_camera_reading"
    assert first_assessment.comparative_score == 1
    assert second_assessment.comparative_score == 1
    assert "type 'thermal_camera_reading'" in (
        first_assessment.contributions[0].explanation
    )
    assert "Text claims" not in first_assessment.explanation
    assert "Arbitrary caller rationale" not in first_assessment.explanation
    assert result.ranking_status is RankingStatus.TIED_LEADERS
    assert result.leader_ids == ("hyp-custom", "hyp-other")


def test_engine_evaluates_roles_not_sprint9_status_or_rationale() -> None:
    hypothesis = _hypothesis(
        "hyp-unassessed",
        (EvidenceRole.SUPPORTS,),
        status=HypothesisStatus.UNASSESSED,
        rationale="Caller note says contradicted, but this is not evaluated.",
    )
    result = _evaluate(hypothesis)
    assessment = result.assessments[0]

    assert assessment.hypothesis is hypothesis
    assert assessment.status is ReasoningStatus.SUPPORTED_BY_EVIDENCE
    assert assessment.comparative_score == 1
    assert hypothesis.status is HypothesisStatus.UNASSESSED
    assert hypothesis.rationale == (
        "Caller note says contradicted, but this is not evaluated."
    )
    assert "Caller note" not in assessment.explanation
    assert "Caller note" not in result.explanation

    assessed_input = _hypothesis(
        "hyp-assessed",
        (EvidenceRole.SUPPORTS,),
        status=HypothesisStatus.SUPPORTED,
    )
    assessed_result = _evaluate(assessed_input)
    assessed = assessed_result.assessments[0]
    assert assessed.status is ReasoningStatus.SUPPORTED_BY_EVIDENCE
    assert assessed.status is not HypothesisStatus.SUPPORTED
    assert assessed.comparative_score == 1


def test_engine_does_not_mutate_sprint9_inputs() -> None:
    evidence = _evidence("ev-immutable")
    link = _link(evidence, EvidenceRole.SUPPORTS)
    hypothesis = RootCauseHypothesis(
        hypothesis_id="hyp-immutable",
        description="Evidence must remain unchanged",
        category="test_category",
        status=HypothesisStatus.SUPPORTED,
        evidence=(link,),
        rationale="Original rationale.",
    )
    result = _evaluate(hypothesis)

    assert hypothesis.hypothesis_id == "hyp-immutable"
    assert hypothesis.status is HypothesisStatus.SUPPORTED
    assert hypothesis.evidence == (link,)
    assert hypothesis.evidence[0] is link
    assert hypothesis.evidence[0].evidence is evidence
    assert hypothesis.rationale == "Original rationale."
    assert result.assessments[0].hypothesis is hypothesis
    assert result.assessments[0].contributions[0].evidence is evidence


def test_engine_determinism_repeated_and_input_order_independent() -> None:
    hypotheses = (
        _hypothesis("hyp-b", (EvidenceRole.SUPPORTS,)),
        _hypothesis("hyp-a", (EvidenceRole.CONTRADICTS,)),
        _hypothesis("hyp-c", (EvidenceRole.CONTEXTUAL,)),
    )
    reasoner = RootCauseReasoner()
    first = reasoner.evaluate(hypotheses)
    second = reasoner.evaluate(hypotheses)
    reversed_result = reasoner.evaluate(tuple(reversed(hypotheses)))
    generated_result = reasoner.evaluate(
        hypothesis for hypothesis in reversed(hypotheses)
    )
    fresh_reasoner_result = RootCauseReasoner().evaluate(hypotheses)

    assert first is not second
    assert first == second == reversed_result == generated_result
    assert first == fresh_reasoner_result
    assert hash(first) == hash(second) == hash(reversed_result)
    assert first.explanation == reversed_result.explanation
    assert first.leader_ids == ("hyp-b",)
    assert first.ranking_status is RankingStatus.UNIQUE_LEADER


def test_duplicate_hypothesis_ids_are_rejected_after_normalization() -> None:
    first = _hypothesis("hyp-1", (EvidenceRole.SUPPORTS,))
    duplicate = _hypothesis("  hyp-1  ", (EvidenceRole.CONTRADICTS,))

    with pytest.raises(
        DuplicateHypothesisError,
        match="duplicate hypothesis_id: 'hyp-1'",
    ):
        _evaluate(first, duplicate)

    assert issubclass(DuplicateHypothesisError, InvalidReasoningInputError)
    assert issubclass(InvalidReasoningInputError, RootCauseValidationError)
    assert issubclass(DuplicateHypothesisError, RootCauseError)
    assert issubclass(DuplicateHypothesisError, ValueError)


@pytest.mark.parametrize(
    "value",
    [
        "not an iterable of hypotheses",
        b"bytes",
        bytearray(b"bytes"),
        None,
        42,
    ],
)
def test_engine_rejects_invalid_hypothesis_iterables(value: object) -> None:
    with pytest.raises(TypeError, match="iterable of RootCauseHypothesis"):
        RootCauseReasoner().evaluate(value)  # type: ignore[arg-type]


def test_engine_rejects_single_hypothesis_as_iterable_argument() -> None:
    with pytest.raises(TypeError, match="not a single RootCauseHypothesis"):
        RootCauseReasoner().evaluate(_hypothesis())  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "entries",
    [
        [None],
        [_evidence()],
        ["hyp-1"],
        [_hypothesis(), None],
        [_hypothesis(), _evidence()],
    ],
)
def test_engine_rejects_invalid_hypothesis_entries(
    entries: list[object],
) -> None:
    with pytest.raises(TypeError, match=r"hypotheses\[\d+\] must be"):
        RootCauseReasoner().evaluate(entries)  # type: ignore[arg-type]


def test_large_evidence_collection_is_deterministic_and_traceable() -> None:
    hypotheses: list[RootCauseHypothesis] = []
    for index in range(150):
        if index % 3 == 0:
            roles = (
                EvidenceRole.SUPPORTS,
                EvidenceRole.CONTEXTUAL,
                EvidenceRole.SUPPORTS,
            )
        elif index % 3 == 1:
            roles = (
                EvidenceRole.SUPPORTS,
                EvidenceRole.CONTRADICTS,
                EvidenceRole.CONTEXTUAL,
            )
        else:
            roles = (
                EvidenceRole.CONTRADICTS,
                EvidenceRole.CONTEXTUAL,
                EvidenceRole.CONTEXTUAL,
            )
        hypotheses.append(_hypothesis(f"hyp-{index:03d}", roles))

    reasoner = RootCauseReasoner()
    result = reasoner.evaluate(hypotheses)
    repeated = reasoner.evaluate(hypotheses)

    assert result == repeated
    assert result.hypothesis_count == 150
    assert sum(
        len(assessment.contributions)
        for assessment in result.assessments
    ) == 450
    assert result.ranking_status is RankingStatus.TIED_LEADERS
    assert len(result.leader_ids) == 50
    assert result.leader_ids == tuple(
        f"hyp-{index:03d}" for index in range(0, 150, 3)
    )
    assert result.rankings[0].rank == 1
    assert result.rankings[0].comparative_score == 2
    assert result.rankings[0].tied is True
    assert result.rankings[49].rank == 1
    assert result.rankings[50].rank == 51
    assert result.rankings[50].comparative_score == 0
    assert result.rankings[50].tied is True
    assert result.rankings[99].rank == 51
    assert result.rankings[100].rank == 101
    assert result.rankings[100].comparative_score == -1
    assert result.rankings[100].tied is True
    assert result.rankings[149].rank == 101
    assert all(
        tuple(item.evidence_id for item in assessment.contributions)
        == tuple(
            link.evidence_id
            for link in assessment.hypothesis.evidence
        )
        for assessment in result.assessments
    )
    assert "rank 1 (tied)" in result.explanation
    assert "rank 101 (tied)" in result.explanation
