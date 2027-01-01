"""Tests for the Sprint 11 root-cause explanation and reporting engine."""

from __future__ import annotations

import subprocess
import sys
from dataclasses import FrozenInstanceError, replace
from pathlib import Path

import pytest

import fuckkit
import fuckkit.root_cause as root_cause
from fuckkit import (
    REASONING_METHODOLOGY,
    REPORT_LIMITATIONS,
    REPORT_SCHEMA,
    REPORT_SCHEMA_VERSION,
    Evidence,
    EvidenceRole,
    EvidenceTrace,
    EvidenceType,
    HypothesisEvidence,
    HypothesisExplanation,
    HypothesisRanking,
    HypothesisStatus,
    InvalidReportError,
    RankingExplanation,
    RankingStatus,
    ReasoningResult,
    ReasoningStatus,
    ReportSerializationError,
    ReportSummary,
    RootCauseError,
    RootCauseHypothesis,
    RootCauseReasoner,
    RootCauseReporter,
    RootCauseReport,
    RootCauseValidationError,
    report_from_dict,
    report_from_json,
    report_to_dict,
    report_to_json,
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


def _result(*hypotheses: RootCauseHypothesis) -> ReasoningResult:
    return RootCauseReasoner().evaluate(hypotheses)


def _report(*hypotheses: RootCauseHypothesis) -> RootCauseReport:
    return RootCauseReporter().generate(_result(*hypotheses))


# ---------------------------------------------------------------------------
# Constants and reporter identity
# ---------------------------------------------------------------------------


def test_report_limitations_are_explicit_and_stable() -> None:
    assert isinstance(REPORT_LIMITATIONS, tuple)
    assert len(REPORT_LIMITATIONS) >= 4
    assert all(
        isinstance(item, str) and item.strip()
        for item in REPORT_LIMITATIONS
    )
    assert any("not probabilities" in item for item in REPORT_LIMITATIONS)
    assert any("ties remain unresolved" in item for item in REPORT_LIMITATIONS)
    assert RootCauseReporter().methodology == REASONING_METHODOLOGY
    assert RootCauseReporter().methodology == "unit_evidence_balance_v1"


def test_sprint_11_public_exports_and_error_hierarchy() -> None:
    sprint_11_names = {
        "EvidenceTrace",
        "HypothesisExplanation",
        "InvalidReportError",
        "REPORT_LIMITATIONS",
        "REPORT_SCHEMA",
        "REPORT_SCHEMA_VERSION",
        "RankingExplanation",
        "ReportSerializationError",
        "ReportSummary",
        "RootCauseReport",
        "RootCauseReporter",
        "report_from_dict",
        "report_from_json",
        "report_to_dict",
        "report_to_json",
    }
    assert len(root_cause.__all__) == len(set(root_cause.__all__))
    assert len(fuckkit.__all__) == len(set(fuckkit.__all__))
    assert sprint_11_names <= set(root_cause.__all__)
    assert sprint_11_names <= set(fuckkit.__all__)
    for name in sprint_11_names:
        assert getattr(fuckkit, name) is getattr(root_cause, name)

    assert REPORT_SCHEMA == "fuckkit.root_cause.report"
    assert REPORT_SCHEMA_VERSION == 1
    assert issubclass(InvalidReportError, RootCauseValidationError)
    assert issubclass(InvalidReportError, RootCauseError)
    assert issubclass(InvalidReportError, ValueError)
    assert issubclass(ReportSerializationError, InvalidReportError)
    assert issubclass(ReportSerializationError, RootCauseError)
    assert issubclass(ReportSerializationError, ValueError)


def test_reporting_and_serialization_do_not_import_ml_dependencies() -> None:
    package_root = str(Path(fuckkit.__file__).resolve().parent.parent)
    search_paths = [package_root]
    for path in sys.path:
        if path and path not in search_paths and Path(path).is_dir():
            search_paths.append(path)
    script = (
        "import sys\n"
        "for path in reversed(sys.argv[1:]):\n"
        "    if path not in sys.path:\n"
        "        sys.path.insert(0, path)\n"
        "assert 'sklearn' not in sys.modules\n"
        "assert 'numpy' not in sys.modules\n"
        "import fuckkit\n"
        "import fuckkit.root_cause\n"
        "from fuckkit import (\n"
        "    Evidence, EvidenceRole, EvidenceType, HypothesisEvidence,\n"
        "    RootCauseHypothesis, RootCauseReasoner, RootCauseReporter,\n"
        "    report_from_json, report_to_json,\n"
        ")\n"
        "evidence = Evidence(\n"
        "    evidence_id='ev-1',\n"
        "    evidence_type=EvidenceType.LOG,\n"
        "    content='Pump P-17 reported a seal leak.',\n"
        "    source='pump-controller.log',\n"
        ")\n"
        "hypothesis = RootCauseHypothesis(\n"
        "    hypothesis_id='hyp-1',\n"
        "    description='Cooling pump failure caused overheating',\n"
        "    evidence=(\n"
        "        HypothesisEvidence(evidence, EvidenceRole.SUPPORTS),\n"
        "    ),\n"
        ")\n"
        "result = RootCauseReasoner().evaluate((hypothesis,))\n"
        "report = RootCauseReporter().generate(result)\n"
        "payload = report_to_json(report)\n"
        "assert report_from_json(payload) == report\n"
        "assert 'sklearn' not in sys.modules\n"
        "assert 'numpy' not in sys.modules\n"
        "print('ok')\n"
    )
    completed = subprocess.run(
        [sys.executable, "-I", "-S", "-c", script, *search_paths],
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    assert completed.stdout.strip() == "ok"


# ---------------------------------------------------------------------------
# Valid reports, structure, immutability, hashability
# ---------------------------------------------------------------------------


def test_valid_report_contains_all_required_structured_parts() -> None:
    evidence = _evidence(
        "ev-support",
        evidence_type=EvidenceType.LOG,
        content="SECRET_EVIDENCE_CONTENT_NEVER_IN_NARRATIVE",
        source="pump-controller.log",
    )
    hypothesis = RootCauseHypothesis(
        hypothesis_id="hyp-leg",
        description="Pump seal leak caused overheating",
        category="mechanical_failure",
        status=HypothesisStatus.SUPPORTED,
        evidence=(_link(evidence, EvidenceRole.SUPPORTS),),
        rationale="CALLER_RATIONALE_TEXT",
    )
    result = _result(hypothesis)
    report = RootCauseReporter().generate(result)

    assert isinstance(report, RootCauseReport)
    assert report.methodology == REASONING_METHODOLOGY
    assert report.hypothesis_ids == ("hyp-leg",)
    assert report.hypothesis_count == 1
    assert report.limitations == REPORT_LIMITATIONS
    assert report.ranking_status is RankingStatus.UNIQUE_LEADER
    assert report.leader_ids == ("hyp-leg",)
    assert isinstance(report.ranking_explanation, RankingExplanation)
    assert isinstance(report.summary, ReportSummary)

    explanation = report.explanation_for("hyp-leg")
    assert report.explanation_for("hyp-leg") is explanation
    assert isinstance(explanation, HypothesisExplanation)
    assert explanation.assessment is result.assessments[0]
    assert explanation.ranking is result.rankings[0]
    assert explanation.hypothesis is hypothesis
    assert explanation.hypothesis_id == "hyp-leg"
    assert explanation.description == "Pump seal leak caused overheating"
    assert explanation.category == "mechanical_failure"
    assert explanation.rationale == "CALLER_RATIONALE_TEXT"
    assert explanation.hypothesis_status is HypothesisStatus.SUPPORTED
    assert explanation.status is ReasoningStatus.SUPPORTED_BY_EVIDENCE
    assert explanation.comparative_score == 1
    assert explanation.rank == 1
    assert explanation.tied is False
    assert explanation.is_leader is True
    assert explanation.assessment_explanation == (
        explanation.assessment.explanation
    )

    traces = explanation.evidence_traces
    assert len(traces) == 1
    trace = traces[0]
    assert isinstance(trace, EvidenceTrace)
    assert trace.evidence is evidence
    assert trace.evidence_id == "ev-support"
    assert trace.evidence_type == "log"
    assert trace.role is EvidenceRole.SUPPORTS
    assert trace.source == "pump-controller.log"
    assert trace.content == "SECRET_EVIDENCE_CONTENT_NEVER_IN_NARRATIVE"
    assert trace.hypothesis_id == "hyp-leg"
    assert trace.position == 0
    assert trace.contribution == 1
    assert explanation.supporting_evidence == (trace,)
    assert explanation.contradicting_evidence == ()
    assert explanation.contextual_evidence == ()
    assert explanation.supporting_evidence_ids == ("ev-support",)
    assert report.evidence_traces == (trace,)

    assert report.summary.hypothesis_count == 1
    assert report.summary.supported_by_evidence_count == 1
    assert report.summary.evidence_association_count == 1
    assert report.summary.supporting_association_count == 1
    assert report.summary.ranking_status is RankingStatus.UNIQUE_LEADER
    assert report.summary.leader_ids == ("hyp-leg",)

    narrative = explanation.explanation
    assert "hyp-leg" in narrative
    assert "Pump seal leak caused overheating" in narrative
    assert "supported_by_evidence" in narrative
    assert "comparative score +1" in narrative
    assert "competition rank 1" in narrative
    assert "ev-support" in narrative
    assert "pump-controller.log" in narrative
    assert "SECRET_EVIDENCE_CONTENT_NEVER_IN_NARRATIVE" not in narrative
    assert "CALLER_RATIONALE_TEXT" not in narrative
    assert "does not prove" in narrative
    assert "not a probability" in narrative

    full = report.explanation
    assert "unit_evidence_balance_v1" in full
    assert "hyp-leg" in full
    assert "pump-controller.log" in full
    assert "SECRET_EVIDENCE_CONTENT_NEVER_IN_NARRATIVE" not in full
    assert "CALLER_RATIONALE_TEXT" not in full
    assert all(limitation in full for limitation in REPORT_LIMITATIONS)

    with pytest.raises(KeyError):
        report.explanation_for("missing")


def test_report_and_components_are_immutable_and_hashable() -> None:
    hypothesis = _hypothesis(
        "hyp-1", (EvidenceRole.SUPPORTS, EvidenceRole.CONTEXTUAL)
    )
    first = _report(hypothesis)
    second = _report(hypothesis)

    assert first == second
    assert hash(first) == hash(second)
    assert first.explanation == second.explanation
    explanation = first.explanations[0]
    assert explanation == second.explanations[0]
    assert hash(explanation) == hash(second.explanations[0])
    assert first.summary == second.summary
    assert hash(first.summary) == hash(second.summary)
    assert first.ranking_explanation == second.ranking_explanation
    assert hash(first.ranking_explanation) == hash(
        second.ranking_explanation
    )
    traces = explanation.evidence_traces
    assert traces == explanation.evidence_traces
    assert hash(traces[0]) == hash(explanation.evidence_traces[0])
    assert traces[0].evidence_contribution is (
        explanation.assessment.contributions[0]
    )

    with pytest.raises(FrozenInstanceError):
        first.explanations = ()  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        first.methodology = "changed_methodology"  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        explanation.ranking = explanation.ranking  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        first.summary.hypothesis_count = 99  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        traces[0].evidence_contribution = (  # type: ignore[misc]
            explanation.assessment.contributions[1]
        )
    with pytest.raises((AttributeError, TypeError)):
        first.explanations.append(explanation)  # type: ignore[attr-defined]
    with pytest.raises((AttributeError, TypeError)):
        explanation.assessment.contributions.append(  # type: ignore[attr-defined]
            explanation.assessment.contributions[0]
        )
    assert replace(first) == first


def test_report_generation_does_not_mutate_reasoning_result() -> None:
    evidence = _evidence("ev-immutable")
    hypothesis = RootCauseHypothesis(
        hypothesis_id="hyp-immutable",
        description="Immutable cause",
        category="test_category",
        status=HypothesisStatus.SUPPORTED,
        evidence=(_link(evidence, EvidenceRole.SUPPORTS),),
        rationale="Original rationale.",
    )
    result = _result(hypothesis)
    before = (
        result.assessments,
        result.rankings,
        result.ranking_status,
        result.leader_ids,
        result.methodology,
    )
    report = RootCauseReporter().generate(result)

    assert (
        result.assessments,
        result.rankings,
        result.ranking_status,
        result.leader_ids,
        result.methodology,
    ) == before
    assert report.explanations[0].assessment is result.assessments[0]
    assert report.explanations[0].ranking is result.rankings[0]
    assert report.explanations[0].hypothesis is hypothesis
    assert report.explanations[0].evidence_traces[0].evidence is evidence
    assert hypothesis.status is HypothesisStatus.SUPPORTED
    assert hypothesis.rationale == "Original rationale."


# ---------------------------------------------------------------------------
# Empty and single hypothesis reports
# ---------------------------------------------------------------------------


def test_empty_hypothesis_collection_report_is_explicit() -> None:
    report = _report()

    assert report.explanations == ()
    assert report.hypothesis_ids == ()
    assert report.hypothesis_count == 0
    assert report.evidence_traces == ()
    assert report.ranking_status is RankingStatus.NO_HYPOTHESES
    assert report.leader_ids == ()
    assert report.methodology == REASONING_METHODOLOGY
    assert report.limitations == REPORT_LIMITATIONS

    ranking = report.ranking_explanation
    assert ranking.ranking_status is RankingStatus.NO_HYPOTHESES
    assert ranking.leader_ids == ()
    assert ranking.rankings == ()
    assert ranking.top_score is None
    assert ranking.unique_leader_id is None
    assert ranking.non_leader_ids == ()
    assert "No hypotheses were supplied" in ranking.explanation
    with pytest.raises(KeyError):
        ranking.score_difference_from_top("hyp-1")

    summary = report.summary
    assert summary.hypothesis_count == 0
    assert summary.supported_by_evidence_count == 0
    assert summary.contradicted_by_evidence_count == 0
    assert summary.insufficient_evidence_count == 0
    assert summary.conflicting_evidence_count == 0
    assert summary.evidence_association_count == 0
    assert summary.supporting_association_count == 0
    assert summary.contradicting_association_count == 0
    assert summary.contextual_association_count == 0
    assert summary.ranking_status is RankingStatus.NO_HYPOTHESES
    assert summary.leader_ids == ()
    assert "0 hypotheses" in summary.explanation
    assert "no_hypotheses" in summary.explanation

    narrative = report.explanation
    assert "No hypothesis explanations are present." in narrative
    assert "No hypotheses were supplied" in narrative
    assert "no_hypotheses" in narrative
    assert "not probabilities" in narrative
    with pytest.raises(KeyError):
        report.explanation_for("missing")


def test_single_hypothesis_without_evidence_is_insufficient_and_ranked() -> (
    None
):
    report = _report(_hypothesis("hyp-only"))
    explanation = report.explanations[0]

    assert explanation.status is ReasoningStatus.INSUFFICIENT_EVIDENCE
    assert explanation.comparative_score == 0
    assert explanation.rank == 1
    assert explanation.tied is False
    assert explanation.is_leader is True
    assert explanation.evidence_traces == ()
    assert explanation.supporting_evidence == ()
    assert explanation.contradicting_evidence == ()
    assert explanation.contextual_evidence == ()
    assert report.ranking_status is RankingStatus.UNIQUE_LEADER
    assert report.ranking_explanation.unique_leader_id == "hyp-only"
    assert report.ranking_explanation.top_score == 0
    assert report.ranking_explanation.non_leader_ids == ()
    assert report.ranking_explanation.score_difference_from_top(
        "hyp-only"
    ) == 0
    assert report.summary.insufficient_evidence_count == 1
    assert "No supporting or contradicting evidence is present." in (
        explanation.assessment_explanation
    )
    assert "Absence of supporting or contradicting evidence" in (
        explanation.limitations[0]
    )


# ---------------------------------------------------------------------------
# Evidence status preservation
# ---------------------------------------------------------------------------


def test_supported_by_evidence_status_is_preserved_without_proof_claim() -> (
    None
):
    report = _report(
        _hypothesis(
            "hyp-supported",
            (EvidenceRole.SUPPORTS, EvidenceRole.SUPPORTS),
        )
    )
    explanation = report.explanations[0]

    assert explanation.status is ReasoningStatus.SUPPORTED_BY_EVIDENCE
    assert explanation.comparative_score == 2
    assert report.summary.supported_by_evidence_count == 1
    assert "supported_by_evidence" in explanation.explanation
    assert "does not prove" in explanation.assessment_explanation
    assert "does not prove" in explanation.limitations[0]
    assert "not a probability" in explanation.explanation.lower()
    assert "not probabilities" in report.explanation


def test_contradicted_by_evidence_status_is_preserved_without_rejection_claim() -> (
    None
):
    report = _report(
        _hypothesis("hyp-contradicted", (EvidenceRole.CONTRADICTS,))
    )
    explanation = report.explanations[0]

    assert explanation.status is ReasoningStatus.CONTRADICTED_BY_EVIDENCE
    assert explanation.comparative_score == -1
    assert report.summary.contradicted_by_evidence_count == 1
    assert "contradicted_by_evidence" in explanation.explanation
    assert "does not prove that the hypothesis is impossible" in (
        explanation.assessment_explanation
    )
    assert "false or impossible" in explanation.limitations[0]
    assert report.ranking_status is RankingStatus.UNIQUE_LEADER
    assert report.leader_ids == ("hyp-contradicted",)


def test_insufficient_evidence_status_is_preserved() -> None:
    report = _report(_hypothesis("hyp-insufficient"))
    explanation = report.explanations[0]

    assert explanation.status is ReasoningStatus.INSUFFICIENT_EVIDENCE
    assert explanation.comparative_score == 0
    assert report.summary.insufficient_evidence_count == 1
    assert "insufficient_evidence" in explanation.explanation
    assert "No supporting or contradicting evidence is present." in (
        explanation.explanation
    )
    assert "Absence of supporting or contradicting evidence" in (
        explanation.explanation
    )


def test_conflicting_evidence_status_is_preserved_as_unresolved() -> None:
    report = _report(
        _hypothesis(
            "hyp-conflict",
            (
                EvidenceRole.SUPPORTS,
                EvidenceRole.CONTRADICTS,
                EvidenceRole.SUPPORTS,
            ),
        )
    )
    explanation = report.explanations[0]

    assert explanation.status is ReasoningStatus.CONFLICTING_EVIDENCE
    assert explanation.comparative_score == 1
    assert report.summary.conflicting_evidence_count == 1
    assert "conflicting_evidence" in explanation.explanation
    assert "conflict is unresolved" in explanation.assessment_explanation
    assert "conflict" in explanation.limitations[0]
    assert "does not prove" not in explanation.limitations[0].lower()


def test_contextual_evidence_is_reported_and_excluded_from_score() -> None:
    report = _report(
        _hypothesis(
            "hyp-context",
            (
                EvidenceRole.CONTEXTUAL,
                EvidenceRole.SUPPORTS,
                EvidenceRole.CONTEXTUAL,
                EvidenceRole.CONTRADICTS,
            ),
            evidence_ids=("ev-c0", "ev-s", "ev-c1", "ev-x"),
        )
    )
    explanation = report.explanations[0]

    assert explanation.status is ReasoningStatus.CONFLICTING_EVIDENCE
    assert explanation.comparative_score == 0
    assert explanation.supporting_evidence_ids == ("ev-s",)
    assert explanation.contradicting_evidence_ids == ("ev-x",)
    assert explanation.contextual_evidence_ids == ("ev-c0", "ev-c1")
    assert tuple(
        trace.evidence_id for trace in explanation.contextual_evidence
    ) == ("ev-c0", "ev-c1")
    assert all(
        trace.contribution == 0
        for trace in explanation.contextual_evidence
    )
    assert report.summary.contextual_association_count == 2
    assert report.summary.supporting_association_count == 1
    assert report.summary.contradicting_association_count == 1
    assert report.summary.evidence_association_count == 4
    assert "Contextual evidence is excluded from the comparative score." in (
        explanation.explanation
    )
    assert "Contextual evidence is excluded from the comparative score." in (
        explanation.contextual_evidence[0].explanation
    )

    contextual_only = _report(
        _hypothesis("hyp-only-context", (EvidenceRole.CONTEXTUAL,))
    ).explanations[0]
    assert contextual_only.status is ReasoningStatus.INSUFFICIENT_EVIDENCE
    assert contextual_only.comparative_score == 0
    assert len(contextual_only.contextual_evidence) == 1
    assert "Contextual evidence is excluded" in contextual_only.explanation


# ---------------------------------------------------------------------------
# Evidence traceability
# ---------------------------------------------------------------------------


def test_multiple_evidence_associations_preserve_full_traceability() -> None:
    context = _evidence(
        "ev-context",
        evidence_type="custom_note",
        content="Line one: pressure=4.2 bar\n\tLine two: valve closed",
        source="operator report",
    )
    support_one = _evidence(
        "ev-support-1",
        evidence_type=EvidenceType.LOG,
        content="SECRET_SUPPORT_CONTENT",
        source="pump-controller.log",
    )
    contradiction = _evidence(
        "ev-contradict",
        evidence_type=EvidenceType.METRIC,
        content="SECRET_CONTRADICTION_CONTENT",
        source="sensor bus",
    )
    support_two = _evidence(
        "ev-support-2",
        evidence_type=EvidenceType.TEST_RESULT,
        content="SECRET_TEST_CONTENT",
        source="test run 7",
    )
    hypothesis = RootCauseHypothesis(
        hypothesis_id="hyp-trace",
        description="Traceable cause",
        evidence=(
            _link(context, EvidenceRole.CONTEXTUAL),
            _link(support_one, EvidenceRole.SUPPORTS),
            _link(contradiction, EvidenceRole.CONTRADICTS),
            _link(support_two, EvidenceRole.SUPPORTS),
        ),
    )
    report = _report(hypothesis)
    explanation = report.explanations[0]
    traces = explanation.evidence_traces

    assert len(traces) == 4
    assert tuple(trace.position for trace in traces) == (0, 1, 2, 3)
    assert tuple(trace.evidence_id for trace in traces) == (
        "ev-context",
        "ev-support-1",
        "ev-contradict",
        "ev-support-2",
    )
    assert tuple(trace.role for trace in traces) == (
        EvidenceRole.CONTEXTUAL,
        EvidenceRole.SUPPORTS,
        EvidenceRole.CONTRADICTS,
        EvidenceRole.SUPPORTS,
    )
    assert tuple(trace.contribution for trace in traces) == (0, 1, -1, 1)
    assert tuple(trace.evidence for trace in traces) == (
        context,
        support_one,
        contradiction,
        support_two,
    )
    assert traces[0].evidence is context
    assert traces[1].evidence is support_one
    assert traces[2].evidence is contradiction
    assert traces[3].evidence is support_two
    assert traces[0].evidence_type == "custom_note"
    assert traces[0].source == "operator report"
    assert traces[0].content == (
        "Line one: pressure=4.2 bar\n\tLine two: valve closed"
    )
    assert traces[1].evidence_type == "log"
    assert traces[2].evidence_type == "metric"
    assert traces[3].evidence_type == "test_result"
    assert tuple(
        trace.evidence_id for trace in explanation.supporting_evidence
    ) == ("ev-support-1", "ev-support-2")
    assert tuple(
        trace.evidence_id for trace in explanation.contradicting_evidence
    ) == ("ev-contradict",)
    assert tuple(
        trace.evidence_id for trace in explanation.contextual_evidence
    ) == ("ev-context",)
    assert all(trace.hypothesis_id == "hyp-trace" for trace in traces)
    assert report.evidence_traces == traces
    assert explanation.comparative_score == 1

    trace_narratives = tuple(trace.explanation for trace in traces)
    assert "'ev-context'" in trace_narratives[0]
    assert "type 'custom_note'" in trace_narratives[0]
    assert "source 'operator report'" in trace_narratives[0]
    assert "is contextual" in trace_narratives[0]
    assert "'hyp-trace'" in trace_narratives[0]
    assert "position 0" in trace_narratives[0]
    assert "contribution 0" in trace_narratives[0]
    assert "'ev-support-1'" in trace_narratives[1]
    assert "supports hypothesis 'hyp-trace'" in trace_narratives[1]
    assert "'ev-contradict'" in trace_narratives[2]
    assert "contradicts hypothesis 'hyp-trace'" in trace_narratives[2]
    assert all(
        "SECRET_" not in narrative
        for narrative in trace_narratives
        + (explanation.explanation, report.explanation)
    )


def test_reused_evidence_is_never_discarded_across_hypotheses() -> None:
    shared = _evidence(
        "ev-shared",
        evidence_type=EvidenceType.LOG,
        content="Shared observed fact.",
        source="shared.log",
    )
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
    report = _report(contextual, supporting, contradicting)

    assert report.hypothesis_ids == (
        "hyp-context",
        "hyp-contradict",
        "hyp-support",
    )
    assert len(report.evidence_traces) == 3
    traces = report.evidence_traces
    assert all(trace.evidence is shared for trace in traces)
    assert all(trace.evidence_id == "ev-shared" for trace in traces)
    assert tuple(trace.hypothesis_id for trace in traces) == (
        "hyp-context",
        "hyp-contradict",
        "hyp-support",
    )
    assert tuple(trace.role for trace in traces) == (
        EvidenceRole.CONTEXTUAL,
        EvidenceRole.CONTRADICTS,
        EvidenceRole.SUPPORTS,
    )
    assert report.explanation_for("hyp-support").status is (
        ReasoningStatus.SUPPORTED_BY_EVIDENCE
    )
    assert report.explanation_for("hyp-support").comparative_score == 1
    assert report.explanation_for("hyp-contradict").status is (
        ReasoningStatus.CONTRADICTED_BY_EVIDENCE
    )
    assert report.explanation_for("hyp-contradict").comparative_score == -1
    assert report.explanation_for("hyp-context").status is (
        ReasoningStatus.INSUFFICIENT_EVIDENCE
    )
    assert report.explanation_for("hyp-context").comparative_score == 0
    assert report.summary.evidence_association_count == 3
    assert report.summary.supporting_association_count == 1
    assert report.summary.contradicting_association_count == 1
    assert report.summary.contextual_association_count == 1
    assert report.ranking_status is RankingStatus.UNIQUE_LEADER
    assert report.leader_ids == ("hyp-support",)
    assert len({trace.explanation for trace in traces}) == 3


# ---------------------------------------------------------------------------
# Ranking explanations
# ---------------------------------------------------------------------------


def test_unique_leader_non_leaders_and_score_differences() -> None:
    report = _report(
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
    ranking = report.ranking_explanation

    assert report.ranking_status is RankingStatus.UNIQUE_LEADER
    assert report.leader_ids == ("alpha",)
    assert ranking.top_score == 3
    assert ranking.unique_leader_id == "alpha"
    assert ranking.non_leader_ids == (
        "beta",
        "gamma",
        "epsilon",
        "delta",
    )
    assert tuple(
        (item.hypothesis_id, item.rank, item.comparative_score, item.tied)
        for item in ranking.rankings
    ) == (
        ("alpha", 1, 3, False),
        ("beta", 2, 1, True),
        ("gamma", 2, 1, True),
        ("epsilon", 4, 0, False),
        ("delta", 5, -1, False),
    )
    assert ranking.score_difference_from_top("alpha") == 0
    assert ranking.score_difference_from_top("beta") == 2
    assert ranking.score_difference_from_top("gamma") == 2
    assert ranking.score_difference_from_top("epsilon") == 3
    assert ranking.score_difference_from_top("delta") == 4
    with pytest.raises(KeyError):
        ranking.score_difference_from_top("missing")

    text = ranking.explanation
    assert (
        "rank 1: 'alpha' (comparative score +3; difference from top: 0)"
        in text
    )
    assert (
        "rank 2 (tied): 'beta', 'gamma' "
        "(comparative score +1; difference from top: 2)"
    ) in text
    assert "rank 4: 'epsilon' (comparative score 0; difference from top: 3)" in text
    assert "rank 5: 'delta' (comparative score -1; difference from top: 4)" in text
    assert "Unique leader: 'alpha' at rank 1 with comparative score +3." in text
    assert "Non-leading hypotheses: 'beta', 'gamma', 'epsilon', 'delta'." in text
    assert "not probabilities" in text

    assert report.summary.hypothesis_count == 5
    assert report.summary.supported_by_evidence_count == 2
    assert report.summary.contradicted_by_evidence_count == 1
    assert report.summary.insufficient_evidence_count == 0
    assert report.summary.conflicting_evidence_count == 2
    assert report.summary.evidence_association_count == 13
    assert report.summary.supporting_association_count == 7
    assert report.summary.contradicting_association_count == 3
    assert report.summary.contextual_association_count == 3
    assert report.summary.ranking_status is RankingStatus.UNIQUE_LEADER
    assert report.summary.leader_ids == ("alpha",)


def test_tied_leaders_never_produce_a_manufactured_winner() -> None:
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
    non_leader = _hypothesis("hyp-c", (EvidenceRole.CONTRADICTS,))
    report = _report(second, non_leader, first)
    ranking = report.ranking_explanation

    assert report.ranking_status is RankingStatus.TIED_LEADERS
    assert report.leader_ids == ("hyp-a", "hyp-b")
    assert report.summary.ranking_status is RankingStatus.TIED_LEADERS
    assert report.summary.leader_ids == ("hyp-a", "hyp-b")
    assert ranking.ranking_status is RankingStatus.TIED_LEADERS
    assert ranking.leader_ids == ("hyp-a", "hyp-b")
    assert ranking.unique_leader_id is None
    assert ranking.top_score == 2
    assert ranking.non_leader_ids == ("hyp-c",)
    assert tuple(
        (item.hypothesis_id, item.rank, item.tied)
        for item in ranking.rankings
    ) == (
        ("hyp-a", 1, True),
        ("hyp-b", 1, True),
        ("hyp-c", 3, False),
    )
    assert ranking.score_difference_from_top("hyp-a") == 0
    assert ranking.score_difference_from_top("hyp-b") == 0
    assert ranking.score_difference_from_top("hyp-c") == 3
    assert report.explanation_for("hyp-a").is_leader is True
    assert report.explanation_for("hyp-a").tied is True
    assert report.explanation_for("hyp-b").is_leader is True
    assert report.explanation_for("hyp-b").tied is True
    assert report.explanation_for("hyp-c").is_leader is False
    assert report.explanation_for("hyp-c").tied is False
    assert report.explanation_for("hyp-a").status is (
        ReasoningStatus.SUPPORTED_BY_EVIDENCE
    )
    assert report.explanation_for("hyp-b").status is (
        ReasoningStatus.CONFLICTING_EVIDENCE
    )

    text = ranking.explanation
    assert "Tied leaders: 'hyp-a', 'hyp-b' share rank 1" in text
    assert "tie is unresolved and no winner is selected" in text
    assert "Canonical identifier order is not a preference." in text
    assert "Unique leader" not in text
    assert "Non-leading hypotheses: 'hyp-c'." in text
    assert "rank 3: 'hyp-c' (comparative score -1; difference from top: 3)" in text

    # Input order and identifier order cannot break the tie.
    reversed_report = _report(non_leader, first, second)
    assert reversed_report == report
    assert reversed_report.leader_ids == ("hyp-a", "hyp-b")
    assert reversed_report.ranking_explanation.unique_leader_id is None


def test_all_zero_score_hypotheses_tie_and_report_insufficient_status() -> (
    None
):
    report = _report(
        _hypothesis("hyp-empty"),
        _hypothesis("hyp-context", (EvidenceRole.CONTEXTUAL,)),
        _hypothesis(
            "hyp-context-many",
            (EvidenceRole.CONTEXTUAL, EvidenceRole.CONTEXTUAL),
        ),
    )

    assert report.ranking_status is RankingStatus.TIED_LEADERS
    assert report.leader_ids == (
        "hyp-context",
        "hyp-context-many",
        "hyp-empty",
    )
    assert report.ranking_explanation.unique_leader_id is None
    assert all(
        explanation.status is ReasoningStatus.INSUFFICIENT_EVIDENCE
        and explanation.comparative_score == 0
        and explanation.rank == 1
        and explanation.tied is True
        for explanation in report.explanations
    )
    assert report.summary.insufficient_evidence_count == 3
    assert report.summary.contextual_association_count == 3


# ---------------------------------------------------------------------------
# Validation of report components
# ---------------------------------------------------------------------------


def test_evidence_trace_validates_wrapped_contribution() -> None:
    with pytest.raises(
        TypeError, match="evidence_contribution must be an EvidenceContribution"
    ):
        EvidenceTrace("not-a-contribution")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="evidence_contribution"):
        EvidenceTrace(None)  # type: ignore[arg-type]


def test_hypothesis_explanation_validation() -> None:
    report = _report(
        _hypothesis("hyp-1", (EvidenceRole.SUPPORTS,))
    )
    valid = report.explanations[0]

    with pytest.raises(TypeError, match="assessment must be"):
        HypothesisExplanation(
            assessment=None,  # type: ignore[arg-type]
            ranking=valid.ranking,
        )
    with pytest.raises(TypeError, match="ranking must be"):
        HypothesisExplanation(
            assessment=valid.assessment,
            ranking=None,  # type: ignore[arg-type]
        )

    wrong_id = replace(valid.ranking, hypothesis_id="hyp-other")
    with pytest.raises(InvalidReportError, match="hypothesis_id"):
        HypothesisExplanation(
            assessment=valid.assessment, ranking=wrong_id
        )

    wrong_score = replace(valid.ranking, comparative_score=99)
    with pytest.raises(InvalidReportError, match="comparative_score"):
        HypothesisExplanation(
            assessment=valid.assessment, ranking=wrong_score
        )

    wrong_status = replace(
        valid.ranking, status=ReasoningStatus.CONTRADICTED_BY_EVIDENCE
    )
    with pytest.raises(InvalidReportError, match="status"):
        HypothesisExplanation(
            assessment=valid.assessment, ranking=wrong_status
        )


def test_ranking_explanation_validation_and_empty_state() -> None:
    report = _report(
        _hypothesis("alpha", (EvidenceRole.SUPPORTS,)),
        _hypothesis("beta", (EvidenceRole.CONTEXTUAL,)),
    )
    valid = report.ranking_explanation
    first, second = valid.rankings

    with pytest.raises(TypeError, match="ranking_status"):
        RankingExplanation(
            ranking_status="unique_leader",  # type: ignore[arg-type]
            leader_ids=valid.leader_ids,
            rankings=valid.rankings,
        )
    with pytest.raises(TypeError, match="leader_ids must be a tuple"):
        RankingExplanation(
            ranking_status=valid.ranking_status,
            leader_ids=["alpha"],  # type: ignore[arg-type]
            rankings=valid.rankings,
        )
    with pytest.raises(TypeError, match="leader_ids must be a tuple"):
        RankingExplanation(
            ranking_status=valid.ranking_status,
            leader_ids=("alpha", 1),  # type: ignore[arg-type]
            rankings=valid.rankings,
        )
    with pytest.raises(TypeError, match="rankings must be a tuple"):
        RankingExplanation(
            ranking_status=valid.ranking_status,
            leader_ids=valid.leader_ids,
            rankings=[first, second],  # type: ignore[arg-type]
        )
    with pytest.raises(TypeError, match="rankings must be a tuple"):
        RankingExplanation(
            ranking_status=valid.ranking_status,
            leader_ids=valid.leader_ids,
            rankings=(first, "not-a-ranking"),  # type: ignore[arg-type]
        )

    with pytest.raises(InvalidReportError, match="duplicate hypothesis IDs"):
        replace(valid, rankings=(first, first))
    with pytest.raises(
        InvalidReportError, match="ordered by descending comparative_score"
    ):
        replace(valid, rankings=(second, first))
    with pytest.raises(InvalidReportError, match="competition ordering"):
        replace(
            valid,
            rankings=(replace(first, rank=2), second),
        )
    with pytest.raises(InvalidReportError, match="tied flag"):
        replace(
            valid,
            rankings=(replace(first, tied=True), second),
        )
    with pytest.raises(InvalidReportError, match="ranking_status"):
        replace(valid, ranking_status=RankingStatus.TIED_LEADERS)
    with pytest.raises(InvalidReportError, match="leader_ids"):
        replace(valid, leader_ids=("beta",))
    with pytest.raises(InvalidReportError, match="leader_ids"):
        replace(valid, leader_ids=("alpha", "beta"))

    empty = RankingExplanation(
        ranking_status=RankingStatus.NO_HYPOTHESES,
        leader_ids=(),
        rankings=(),
    )
    assert empty.top_score is None
    assert empty.unique_leader_id is None
    assert empty.non_leader_ids == ()
    assert empty.explanation.startswith("No hypotheses were supplied")
    assert replace(empty) == empty
    assert hash(empty) == hash(replace(empty))
    with pytest.raises(KeyError):
        empty.score_difference_from_top("hyp-1")
    with pytest.raises(InvalidReportError, match="ranking_status"):
        replace(empty, ranking_status=RankingStatus.UNIQUE_LEADER)
    with pytest.raises(InvalidReportError, match="leader_ids"):
        replace(empty, leader_ids=("hyp-1",))


def test_report_summary_validation_and_consistency() -> None:
    report = _report(
        _hypothesis("hyp-1", (EvidenceRole.SUPPORTS,))
    )
    valid = report.summary

    with pytest.raises(TypeError, match="hypothesis_count"):
        replace(valid, hypothesis_count=True)
    with pytest.raises(TypeError, match="evidence_association_count"):
        replace(valid, evidence_association_count=1.0)
    with pytest.raises(InvalidReportError, match="non-negative"):
        replace(valid, hypothesis_count=-1)
    with pytest.raises(InvalidReportError, match="status counts"):
        replace(valid, supported_by_evidence_count=0)
    with pytest.raises(InvalidReportError, match="role association counts"):
        replace(valid, evidence_association_count=2)
    with pytest.raises(TypeError, match="ranking_status"):
        replace(valid, ranking_status="unique_leader")
    with pytest.raises(TypeError, match="leader_ids must be a tuple"):
        replace(valid, leader_ids=["hyp-1"])
    with pytest.raises(InvalidReportError, match="duplicate identifiers"):
        replace(valid, leader_ids=("hyp-1", "hyp-1"))
    with pytest.raises(InvalidReportError, match="ascending hypothesis_id"):
        replace(valid, leader_ids=("b", "a"))
    with pytest.raises(InvalidReportError, match="no_hypotheses"):
        replace(valid, ranking_status=RankingStatus.NO_HYPOTHESES)
    with pytest.raises(InvalidReportError, match="exactly one"):
        replace(
            valid,
            hypothesis_count=2,
            supported_by_evidence_count=2,
            evidence_association_count=2,
            supporting_association_count=2,
            ranking_status=RankingStatus.UNIQUE_LEADER,
            leader_ids=("hyp-1", "hyp-2"),
        )
    with pytest.raises(InvalidReportError, match="at least two"):
        replace(
            valid,
            ranking_status=RankingStatus.TIED_LEADERS,
        )
    with pytest.raises(InvalidReportError, match="cannot exceed"):
        replace(
            valid,
            ranking_status=RankingStatus.TIED_LEADERS,
            leader_ids=("hyp-1", "hyp-2"),
        )

    empty = replace(
        valid,
        hypothesis_count=0,
        supported_by_evidence_count=0,
        evidence_association_count=0,
        supporting_association_count=0,
        ranking_status=RankingStatus.NO_HYPOTHESES,
        leader_ids=(),
    )
    assert empty.explanation.startswith("Summary: 0 hypotheses")
    with pytest.raises(InvalidReportError, match="must be 0"):
        replace(
            empty,
            evidence_association_count=1,
            contextual_association_count=1,
        )
    with pytest.raises(InvalidReportError, match="no_hypotheses"):
        replace(empty, ranking_status=RankingStatus.UNIQUE_LEADER)
    with pytest.raises(InvalidReportError, match="leader_ids must be empty"):
        replace(empty, leader_ids=("hyp-1",))


def test_root_cause_report_validation_cross_component_rules() -> None:
    report = _report(
        _hypothesis("hyp-1", (EvidenceRole.SUPPORTS,)),
        _hypothesis("hyp-2", (EvidenceRole.CONTRADICTS,)),
    )
    first, second = report.explanations

    with pytest.raises(TypeError, match="explanations must be"):
        replace(report, explanations=[first, second])  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="explanations must be"):
        replace(
            report,
            explanations=(first, "not-an-explanation"),  # type: ignore[arg-type]
        )
    with pytest.raises(TypeError, match="ranking_explanation must be"):
        replace(report, ranking_explanation=None)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="summary must be"):
        replace(report, summary=None)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="methodology must be a str"):
        replace(report, methodology=123)  # type: ignore[arg-type]
    with pytest.raises(InvalidReportError, match="methodology must be"):
        replace(report, methodology="another_method")

    with pytest.raises(InvalidReportError, match="duplicate hypothesis IDs"):
        replace(report, explanations=(first, first))
    with pytest.raises(
        InvalidReportError, match="ordered by ascending hypothesis_id"
    ):
        replace(report, explanations=(second, first))

    empty_ranking = RankingExplanation(
        ranking_status=RankingStatus.NO_HYPOTHESES,
        leader_ids=(),
        rankings=(),
    )
    with pytest.raises(
        InvalidReportError, match="exactly one ranking entry per"
    ):
        replace(report, ranking_explanation=empty_ranking)

    single = _report(
        _hypothesis("hyp-1", (EvidenceRole.SUPPORTS,))
    )
    single_explanation = single.explanations[0]
    changed_ranking = replace(
        single_explanation.ranking,
        status=ReasoningStatus.CONTRADICTED_BY_EVIDENCE,
    )
    changed_ranking_explanation = RankingExplanation(
        ranking_status=RankingStatus.UNIQUE_LEADER,
        leader_ids=("hyp-1",),
        rankings=(changed_ranking,),
    )
    assert changed_ranking_explanation.unique_leader_id == "hyp-1"
    with pytest.raises(
        InvalidReportError, match="each explanation ranking must match"
    ):
        replace(
            single,
            ranking_explanation=changed_ranking_explanation,
        )

    wrong_status_summary = replace(
        single.summary,
        supported_by_evidence_count=0,
        insufficient_evidence_count=1,
    )
    with pytest.raises(
        InvalidReportError, match="summary supported_by_evidence_count"
    ):
        replace(single, summary=wrong_status_summary)

    wrong_role_summary = replace(
        single.summary,
        supporting_association_count=0,
        contextual_association_count=1,
    )
    with pytest.raises(
        InvalidReportError, match="summary supporting_association_count"
    ):
        replace(single, summary=wrong_role_summary)

    tied_report = _report(
        _hypothesis("hyp-1", (EvidenceRole.SUPPORTS,)),
        _hypothesis("hyp-2", (EvidenceRole.SUPPORTS,)),
    )
    wrong_ranking_status_summary = replace(
        tied_report.summary,
        ranking_status=RankingStatus.UNIQUE_LEADER,
        leader_ids=("hyp-1",),
    )
    with pytest.raises(
        InvalidReportError, match="summary ranking_status must match"
    ):
        replace(tied_report, summary=wrong_ranking_status_summary)
    wrong_leaders_summary = replace(
        tied_report.summary,
        leader_ids=("hyp-1", "hyp-3"),
    )
    with pytest.raises(
        InvalidReportError, match="summary leader_ids must match"
    ):
        replace(tied_report, summary=wrong_leaders_summary)


# ---------------------------------------------------------------------------
# Invalid inputs, determinism, repeated generation, large collections
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "value",
    [
        None,
        "not a reasoning result",
        b"bytes",
        42,
        [],
        (),
        RootCauseHypothesis(
            hypothesis_id="hyp-1", description="Candidate cause"
        ),
    ],
)
def test_reporter_rejects_invalid_input_types(value: object) -> None:
    with pytest.raises(TypeError, match="ReasoningResult"):
        RootCauseReporter().generate(value)  # type: ignore[arg-type]


def test_reporter_rejects_assessment_and_report_inputs() -> None:
    result = _result(_hypothesis("hyp-1", (EvidenceRole.SUPPORTS,)))
    report = RootCauseReporter().generate(result)

    for value in (result.assessments[0], result.rankings[0], report):
        with pytest.raises(TypeError, match="ReasoningResult"):
            RootCauseReporter().generate(value)  # type: ignore[arg-type]


def test_repeated_report_generation_is_deterministic() -> None:
    hypotheses = (
        _hypothesis("hyp-b", (EvidenceRole.SUPPORTS,)),
        _hypothesis("hyp-a", (EvidenceRole.CONTRADICTS,)),
        _hypothesis(
            "hyp-c",
            (EvidenceRole.CONTEXTUAL, EvidenceRole.SUPPORTS),
        ),
    )
    result = _result(*hypotheses)
    reporter = RootCauseReporter()
    first = reporter.generate(result)
    second = reporter.generate(result)
    reversed_report = reporter.generate(
        RootCauseReasoner().evaluate(tuple(reversed(hypotheses)))
    )
    fresh_reporter_report = RootCauseReporter().generate(result)

    assert first is not second
    assert first == second == reversed_report == fresh_reporter_report
    assert hash(first) == hash(second) == hash(reversed_report)
    assert first.explanation == second.explanation
    assert first.hypothesis_ids == ("hyp-a", "hyp-b", "hyp-c")
    assert report_ids(first) == report_ids(second)


def report_ids(report: RootCauseReport) -> tuple[tuple[str, ...], ...]:
    return tuple(
        tuple(trace.evidence_id for trace in explanation.evidence_traces)
        for explanation in report.explanations
    )


def test_report_narrative_does_not_interpret_evidence_text() -> None:
    misleading = _evidence(
        "ev-misleading",
        evidence_type="custom_claim_type",
        content=(
            "This evidence clearly CONFIRMS and PROVES a different cause "
            "and should be treated as highly reliable."
        ),
        source="untrusted note",
    )
    hypothesis = RootCauseHypothesis(
        hypothesis_id="hyp-role-authoritative",
        description="Role is authoritative, not evidence wording",
        category="test",
        status=HypothesisStatus.UNASSESSED,
        evidence=(_link(misleading, EvidenceRole.SUPPORTS),),
        rationale="Caller rationale says contradicted, but it is not scored.",
    )
    report = _report(hypothesis)
    explanation = report.explanations[0]

    assert explanation.status is ReasoningStatus.SUPPORTED_BY_EVIDENCE
    assert explanation.comparative_score == 1
    assert "CONFIRMED" not in explanation.explanation
    assert "PROVEN" not in explanation.explanation
    assert "highly reliable" not in explanation.explanation
    assert "CONFIRMED" not in report.explanation
    assert "PROVEN" not in report.explanation
    assert "Caller rationale says" not in report.explanation
    trace = explanation.evidence_traces[0]
    assert trace.evidence is misleading
    assert trace.evidence_type == "custom_claim_type"
    assert trace.source == "untrusted note"
    assert trace.contribution == 1
    assert explanation.rationale == (
        "Caller rationale says contradicted, but it is not scored."
    )
    assert "does not prove" in explanation.explanation


def test_large_report_collection_is_deterministic_and_traceable() -> None:
    hypotheses: list[RootCauseHypothesis] = []
    for index in range(90):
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

    result = _result(*hypotheses)
    report = RootCauseReporter().generate(result)
    repeated = RootCauseReporter().generate(result)

    assert report == repeated
    assert report.hypothesis_count == 90
    assert report.hypothesis_ids == tuple(
        f"hyp-{index:03d}" for index in range(90)
    )
    assert len(report.evidence_traces) == 270
    assert report.ranking_status is RankingStatus.TIED_LEADERS
    assert len(report.leader_ids) == 30
    assert report.leader_ids == tuple(
        f"hyp-{index:03d}" for index in range(0, 90, 3)
    )
    assert report.summary.hypothesis_count == 90
    assert report.summary.supported_by_evidence_count == 30
    assert report.summary.conflicting_evidence_count == 30
    assert report.summary.contradicted_by_evidence_count == 30
    assert report.summary.evidence_association_count == 270
    assert report.summary.supporting_association_count == 90
    assert report.summary.contradicting_association_count == 60
    assert report.summary.contextual_association_count == 120
    assert all(
        tuple(trace.evidence_id for trace in explanation.evidence_traces)
        == tuple(
            link.evidence_id
            for link in explanation.assessment.hypothesis.evidence
        )
        for explanation in report.explanations
    )
    assert "rank 1 (tied)" in report.ranking_explanation.explanation
    assert "rank 61 (tied)" in report.ranking_explanation.explanation
