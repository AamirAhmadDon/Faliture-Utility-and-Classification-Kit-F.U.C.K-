"""Tests for explicit Sprint 11 report serialization and malformed inputs."""

from __future__ import annotations

import copy
import json

import pytest

from fuckkit import (
    REPORT_LIMITATIONS,
    REPORT_SCHEMA,
    REPORT_SCHEMA_VERSION,
    Evidence,
    EvidenceRole,
    EvidenceType,
    HypothesisEvidence,
    HypothesisStatus,
    RankingStatus,
    ReasoningStatus,
    ReportSerializationError,
    RootCauseHypothesis,
    RootCauseReasoner,
    RootCauseReporter,
    RootCauseReport,
    report_from_dict,
    report_from_json,
    report_to_dict,
    report_to_json,
)


def _link(
    evidence: Evidence,
    role: EvidenceRole,
) -> HypothesisEvidence:
    return HypothesisEvidence(evidence=evidence, role=role)


def _rich_report() -> RootCauseReport:
    shared = Evidence(
        evidence_id="ev-shared",
        evidence_type=EvidenceType.LOG,
        content="Line one: seal leak observed\n\tLine two: pump shutdown",
        source="pump-controller.log",
    )
    metric = Evidence(
        evidence_id="ev-metric",
        evidence_type=EvidenceType.METRIC,
        content="Température 92 °C stayed constant.",
        source="sensor bus",
    )
    context = Evidence(
        evidence_id="ev-context",
        evidence_type="custom_trace",
        content="Contextual operator trace entry.",
        source="trace store",
    )
    supported = RootCauseHypothesis(
        hypothesis_id="hyp-supported",
        description="Cooling pump seal leak — café",
        category="mechanical_failure",
        status=HypothesisStatus.SUPPORTED,
        evidence=(
            _link(shared, EvidenceRole.SUPPORTS),
            _link(context, EvidenceRole.CONTEXTUAL),
        ),
        rationale="Log excerpt supports this candidate.",
    )
    contradicted = RootCauseHypothesis(
        hypothesis_id="hyp-contradicted",
        description="Blocked coolant line",
        category="plumbing",
        status=HypothesisStatus.CONTRADICTED,
        evidence=(_link(metric, EvidenceRole.CONTRADICTS),),
    )
    conflicting = RootCauseHypothesis(
        hypothesis_id="hyp-conflicting",
        description="Temperature sensor drift",
        status=HypothesisStatus.CONFLICTING_EVIDENCE,
        evidence=(
            _link(shared, EvidenceRole.SUPPORTS),
            _link(metric, EvidenceRole.CONTRADICTS),
            _link(context, EvidenceRole.CONTEXTUAL),
        ),
        rationale="Mixed evidence remains unresolved.",
    )
    insufficient = RootCauseHypothesis(
        hypothesis_id="hyp-insufficient",
        description="Unidentified transient event",
        status=HypothesisStatus.INSUFFICIENT_EVIDENCE,
        evidence=(_link(context, EvidenceRole.CONTEXTUAL),),
    )
    result = RootCauseReasoner().evaluate(
        (supported, contradicted, conflicting, insufficient)
    )
    return RootCauseReporter().generate(result)


def _tied_report() -> RootCauseReport:
    evidence_a = Evidence(
        evidence_id="ev-a",
        evidence_type=EvidenceType.LOG,
        content="First tied observation.",
        source="source a",
    )
    evidence_b = Evidence(
        evidence_id="ev-b",
        evidence_type=EvidenceType.LOG,
        content="Second tied observation.",
        source="source b",
    )
    first = RootCauseHypothesis(
        hypothesis_id="hyp-b",
        description="Tied cause B",
        evidence=(_link(evidence_b, EvidenceRole.SUPPORTS),),
    )
    second = RootCauseHypothesis(
        hypothesis_id="hyp-a",
        description="Tied cause A",
        evidence=(_link(evidence_a, EvidenceRole.SUPPORTS),),
    )
    return RootCauseReporter().generate(
        RootCauseReasoner().evaluate((first, second))
    )


def _explanation(data: dict[str, object], hypothesis_id: str) -> dict[str, object]:
    explanations = data["explanations"]
    assert isinstance(explanations, list)
    for item in explanations:
        assert isinstance(item, dict)
        if item.get("hypothesis_id") == hypothesis_id:
            return item
    raise AssertionError(f"missing explanation fixture: {hypothesis_id}")


def _evidence_item(
    data: dict[str, object], hypothesis_id: str, index: int
) -> dict[str, object]:
    evidence = _explanation(data, hypothesis_id)["evidence"]
    assert isinstance(evidence, list)
    item = evidence[index]
    assert isinstance(item, dict)
    return item


def _summary(data: dict[str, object]) -> dict[str, object]:
    summary = data["summary"]
    assert isinstance(summary, dict)
    return summary


def _ranking_explanation(data: dict[str, object]) -> dict[str, object]:
    ranking = data["ranking_explanation"]
    assert isinstance(ranking, dict)
    return ranking


def _ranking_item(data: dict[str, object], hypothesis_id: str) -> dict[str, object]:
    rankings = _ranking_explanation(data)["rankings"]
    assert isinstance(rankings, list)
    for item in rankings:
        assert isinstance(item, dict)
        if item.get("hypothesis_id") == hypothesis_id:
            return item
    raise AssertionError(f"missing ranking fixture: {hypothesis_id}")


def _assert_json_compatible(value: object) -> None:
    if value is None or isinstance(value, (str, bool, int)):
        return
    if isinstance(value, list):
        for item in value:
            _assert_json_compatible(item)
        return
    if isinstance(value, dict):
        for key, item in value.items():
            assert isinstance(key, str)
            _assert_json_compatible(item)
        return
    raise AssertionError(f"non-JSON-compatible value: {type(value).__name__}")


# ---------------------------------------------------------------------------
# Schema, dict round trips, ordering, and identity preservation
# ---------------------------------------------------------------------------


def test_schema_constants_are_explicit() -> None:
    assert REPORT_SCHEMA == "fuckkit.root_cause.report"
    assert REPORT_SCHEMA_VERSION == 1
    assert isinstance(REPORT_SCHEMA, str)
    assert type(REPORT_SCHEMA_VERSION) is int


def test_report_to_dict_has_stable_schema_and_ordering() -> None:
    report = _rich_report()
    data = report_to_dict(report)

    assert list(data) == [
        "schema",
        "schema_version",
        "methodology",
        "summary",
        "ranking_explanation",
        "explanations",
        "limitations",
    ]
    assert data["schema"] == REPORT_SCHEMA
    assert data["schema_version"] == REPORT_SCHEMA_VERSION
    assert data["methodology"] == "unit_evidence_balance_v1"
    assert data["limitations"] == list(REPORT_LIMITATIONS)
    _assert_json_compatible(data)

    summary = _summary(data)
    assert list(summary) == [
        "hypothesis_count",
        "supported_by_evidence_count",
        "contradicted_by_evidence_count",
        "insufficient_evidence_count",
        "conflicting_evidence_count",
        "evidence_association_count",
        "supporting_association_count",
        "contradicting_association_count",
        "contextual_association_count",
        "ranking_status",
        "leader_ids",
    ]
    assert summary["hypothesis_count"] == 4
    assert summary["supported_by_evidence_count"] == 1
    assert summary["contradicted_by_evidence_count"] == 1
    assert summary["insufficient_evidence_count"] == 1
    assert summary["conflicting_evidence_count"] == 1
    assert summary["evidence_association_count"] == 7
    assert summary["supporting_association_count"] == 2
    assert summary["contradicting_association_count"] == 2
    assert summary["contextual_association_count"] == 3
    assert summary["ranking_status"] == "unique_leader"
    assert summary["leader_ids"] == ["hyp-supported"]

    ranking = _ranking_explanation(data)
    assert list(ranking) == ["ranking_status", "leader_ids", "rankings"]
    assert ranking["ranking_status"] == "unique_leader"
    assert ranking["leader_ids"] == ["hyp-supported"]
    rankings = ranking["rankings"]
    assert isinstance(rankings, list)
    assert [
        (
            item["hypothesis_id"],
            item["rank"],
            item["comparative_score"],
            item["status"],
            item["tied"],
        )
        for item in rankings
    ] == [
        ("hyp-supported", 1, 1, "supported_by_evidence", False),
        ("hyp-conflicting", 2, 0, "conflicting_evidence", True),
        ("hyp-insufficient", 2, 0, "insufficient_evidence", True),
        ("hyp-contradicted", 4, -1, "contradicted_by_evidence", False),
    ]

    explanations = data["explanations"]
    assert isinstance(explanations, list)
    assert [item["hypothesis_id"] for item in explanations] == [
        "hyp-conflicting",
        "hyp-contradicted",
        "hyp-insufficient",
        "hyp-supported",
    ]
    supported = _explanation(data, "hyp-supported")
    assert list(supported) == [
        "hypothesis_id",
        "description",
        "category",
        "rationale",
        "hypothesis_status",
        "reasoning_status",
        "comparative_score",
        "rank",
        "tied",
        "evidence",
    ]
    assert supported["description"] == "Cooling pump seal leak — café"
    assert supported["category"] == "mechanical_failure"
    assert supported["rationale"] == "Log excerpt supports this candidate."
    assert supported["hypothesis_status"] == "supported"
    assert supported["reasoning_status"] == "supported_by_evidence"
    assert supported["comparative_score"] == 1
    assert supported["rank"] == 1
    assert supported["tied"] is False
    assert supported["evidence"] == [
        {
            "evidence_id": "ev-shared",
            "evidence_type": "log",
            "content": "Line one: seal leak observed\n\tLine two: pump shutdown",
            "source": "pump-controller.log",
            "role": "supports",
            "position": 0,
            "contribution": 1,
        },
        {
            "evidence_id": "ev-context",
            "evidence_type": "custom_trace",
            "content": "Contextual operator trace entry.",
            "source": "trace store",
            "role": "contextual",
            "position": 1,
            "contribution": 0,
        },
    ]
    context_only = _explanation(data, "hyp-insufficient")
    assert context_only["category"] is None
    assert context_only["rationale"] is None
    assert context_only["hypothesis_status"] == "insufficient_evidence"
    assert context_only["reasoning_status"] == "insufficient_evidence"
    assert context_only["evidence"] == [
        {
            "evidence_id": "ev-context",
            "evidence_type": "custom_trace",
            "content": "Contextual operator trace entry.",
            "source": "trace store",
            "role": "contextual",
            "position": 0,
            "contribution": 0,
        }
    ]


def test_report_dict_round_trip_preserves_report_and_traceability() -> None:
    report = _rich_report()
    data = report_to_dict(report)
    restored = report_from_dict(data)

    assert restored == report
    assert hash(restored) == hash(report)
    assert restored.explanation == report.explanation
    assert restored.summary == report.summary
    assert restored.ranking_explanation == report.ranking_explanation
    assert restored.limitations == REPORT_LIMITATIONS
    assert restored.hypothesis_ids == report.hypothesis_ids
    assert restored.leader_ids == report.leader_ids
    assert restored.ranking_status is RankingStatus.UNIQUE_LEADER

    for original, copied in zip(
        report.explanations, restored.explanations, strict=True
    ):
        assert copied == original
        assert copied.hypothesis_id == original.hypothesis_id
        assert copied.description == original.description
        assert copied.category == original.category
        assert copied.rationale == original.rationale
        assert copied.hypothesis_status is original.hypothesis_status
        assert copied.status is original.status
        assert copied.comparative_score == original.comparative_score
        assert copied.rank == original.rank
        assert copied.tied is original.tied
        assert len(copied.evidence_traces) == len(original.evidence_traces)
        for trace, original_trace in zip(
            copied.evidence_traces,
            original.evidence_traces,
            strict=True,
        ):
            assert trace == original_trace
            assert trace.evidence_id == original_trace.evidence_id
            assert trace.evidence_type == original_trace.evidence_type
            assert trace.content == original_trace.content
            assert trace.source == original_trace.source
            assert trace.role is original_trace.role
            assert trace.hypothesis_id == original_trace.hypothesis_id
            assert trace.position == original_trace.position
            assert trace.contribution == original_trace.contribution
            assert trace.evidence == original_trace.evidence

    # Shared evidence remains associated with each hypothesis with its role.
    restored_supported = restored.explanation_for("hyp-supported")
    restored_conflicting = restored.explanation_for("hyp-conflicting")
    restored_contradicted = restored.explanation_for("hyp-contradicted")
    assert restored_supported.evidence_traces[0].evidence_id == "ev-shared"
    assert restored_supported.evidence_traces[0].role is EvidenceRole.SUPPORTS
    assert restored_conflicting.evidence_traces[0].evidence_id == "ev-shared"
    assert restored_conflicting.evidence_traces[0].role is (
        EvidenceRole.SUPPORTS
    )
    assert restored_conflicting.evidence_traces[1].evidence_id == "ev-metric"
    assert restored_conflicting.evidence_traces[1].role is (
        EvidenceRole.CONTRADICTS
    )
    assert restored_contradicted.evidence_traces[0].evidence_id == "ev-metric"
    assert restored_contradicted.evidence_traces[0].role is (
        EvidenceRole.CONTRADICTS
    )
    restored_context = restored.explanation_for(
        "hyp-insufficient"
    ).evidence_traces[0]
    assert restored_context.evidence_id == "ev-context"
    assert restored_context.evidence_type == "custom_trace"
    assert restored_context.source == "trace store"
    assert restored_context.role is EvidenceRole.CONTEXTUAL

    # Ties are preserved and no unique winner is invented.
    restored_conflicting = restored.explanation_for("hyp-conflicting")
    restored_insufficient = restored.explanation_for("hyp-insufficient")
    assert restored_conflicting.rank == 2
    assert restored_conflicting.tied is True
    assert restored_insufficient.rank == 2
    assert restored_insufficient.tied is True
    assert restored_conflicting.status is (
        ReasoningStatus.CONFLICTING_EVIDENCE
    )
    assert restored_insufficient.status is (
        ReasoningStatus.INSUFFICIENT_EVIDENCE
    )


def test_report_dict_returns_independent_mutable_containers() -> None:
    report = _rich_report()
    expected = report_to_dict(report)
    data = report_to_dict(report)

    assert data == expected
    summary = _summary(data)
    summary["hypothesis_count"] = 999
    explanations = data["explanations"]
    assert isinstance(explanations, list)
    explanations[0]["description"] = "tampered"
    explanations.clear()
    limitations = data["limitations"]
    assert isinstance(limitations, list)
    limitations.clear()

    assert report.summary.hypothesis_count == 4
    assert report.hypothesis_count == 4
    assert report.explanations[0].description != "tampered"
    assert report.limitations == REPORT_LIMITATIONS
    assert report_to_dict(report) == expected


# ---------------------------------------------------------------------------
# JSON round trips and deterministic serialization
# ---------------------------------------------------------------------------


def test_json_round_trip_is_deterministic_and_preserves_content() -> None:
    report = _rich_report()
    payload = report_to_json(report)

    assert isinstance(payload, str)
    assert json.loads(payload) == report_to_dict(report)
    assert report_to_json(report) == payload
    assert "Température 92 °C" in payload
    assert "\\n\\t" in payload

    restored = report_from_json(payload)
    assert restored == report
    assert hash(restored) == hash(report)
    assert restored.explanation == report.explanation
    assert restored.explanation_for("hyp-supported").evidence_traces[
        0
    ].content == "Line one: seal leak observed\n\tLine two: pump shutdown"

    for indent in (None, 0, 4):
        variant = report_to_json(report, indent=indent)
        assert isinstance(variant, str)
        assert report_from_json(variant) == report
        assert json.loads(variant) == report_to_dict(report)


def test_empty_and_tied_reports_round_trip_dict_and_json() -> None:
    empty = RootCauseReporter().generate(RootCauseReasoner().evaluate(()))
    tied = _tied_report()

    assert tied.ranking_status is RankingStatus.TIED_LEADERS
    assert tied.ranking_explanation.unique_leader_id is None
    assert tied.leader_ids == ("hyp-a", "hyp-b")

    for report in (empty, tied):
        restored_dict = report_from_dict(report_to_dict(report))
        restored_json = report_from_json(report_to_json(report))
        assert restored_dict == report
        assert restored_json == report
        assert hash(restored_dict) == hash(report)
        assert hash(restored_json) == hash(report)
        assert restored_dict.explanation == report.explanation
        assert restored_json.ranking_explanation == report.ranking_explanation

    restored_tied = report_from_json(report_to_json(tied))
    assert restored_tied.ranking_status is RankingStatus.TIED_LEADERS
    assert restored_tied.leader_ids == ("hyp-a", "hyp-b")
    assert restored_tied.ranking_explanation.unique_leader_id is None
    assert "tie is unresolved" in (
        restored_tied.ranking_explanation.explanation
    )
    restored_empty = report_from_dict(report_to_dict(empty))
    assert restored_empty.hypothesis_count == 0
    assert restored_empty.ranking_status is RankingStatus.NO_HYPOTHESES
    assert restored_empty.summary.hypothesis_count == 0


# ---------------------------------------------------------------------------
# Invalid input types for serialization entry points
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("value", [None, "text", 123, [], {}])
def test_report_to_dict_rejects_non_report(value: object) -> None:
    with pytest.raises(TypeError, match="RootCauseReport"):
        report_to_dict(value)  # type: ignore[arg-type]


@pytest.mark.parametrize("value", [None, "text", 123, [], {}])
def test_report_to_json_rejects_non_report(value: object) -> None:
    with pytest.raises(TypeError, match="RootCauseReport"):
        report_to_json(value)  # type: ignore[arg-type]


@pytest.mark.parametrize("value", [None, [], "text", 42, (), b"bytes"])
def test_report_from_dict_rejects_non_dict(value: object) -> None:
    with pytest.raises(TypeError, match="dict"):
        report_from_dict(value)  # type: ignore[arg-type]


@pytest.mark.parametrize("value", [None, b"{}", 42, [], {}])
def test_report_from_json_rejects_non_string(value: object) -> None:
    with pytest.raises(TypeError, match="str"):
        report_from_json(value)  # type: ignore[arg-type]


@pytest.mark.parametrize("indent", [True, False, "2", 2.0])
def test_report_to_json_rejects_invalid_indent_types(indent: object) -> None:
    with pytest.raises(TypeError, match="indent"):
        report_to_json(_rich_report(), indent=indent)  # type: ignore[arg-type]


def test_report_to_json_rejects_negative_indent() -> None:
    with pytest.raises(ValueError, match="non-negative"):
        report_to_json(_rich_report(), indent=-1)


# ---------------------------------------------------------------------------
# Malformed dictionary payloads
# ---------------------------------------------------------------------------


def _mutated(mutator) -> dict[str, object]:
    data = report_to_dict(_rich_report())
    mutator(data)
    return data


@pytest.mark.parametrize(
    ("mutator", "match"),
    [
        (lambda data: data.pop("schema"), "missing keys"),
        (lambda data: data.__setitem__("extra", 1), "unexpected keys"),
        (lambda data: data.__setitem__("schema", "other"), "schema"),
        (lambda data: data.__setitem__("schema", None), "schema must be a string"),
        (
            lambda data: data.__setitem__("schema_version", 2),
            "schema_version",
        ),
        (
            lambda data: data.__setitem__("schema_version", True),
            "schema_version must be an int",
        ),
        (
            lambda data: data.__setitem__("schema_version", "1"),
            "schema_version must be an int",
        ),
        (
            lambda data: data.__setitem__("schema_version", 1.0),
            "schema_version must be an int",
        ),
        (
            lambda data: data.__setitem__("methodology", "other"),
            "methodology",
        ),
        (
            lambda data: data.__setitem__("methodology", 123),
            "methodology must be a string",
        ),
        (
            lambda data: data.__setitem__(
                "limitations", list(REPORT_LIMITATIONS)[:-1]
            ),
            "limitations",
        ),
        (
            lambda data: data.__setitem__("limitations", "not-a-list"),
            "limitations must be a list",
        ),
        (
            lambda data: data.__setitem__(
                "limitations",
                [123] + list(REPORT_LIMITATIONS)[1:],
            ),
            "must be a string",
        ),
        (
            lambda data: data.__setitem__(
                "limitations",
                list(reversed(REPORT_LIMITATIONS)),
            ),
            "limitations",
        ),
    ],
)
def test_report_from_dict_rejects_bad_top_level(
    mutator, match: str
) -> None:
    data = _mutated(mutator)
    with pytest.raises(ReportSerializationError, match=match):
        report_from_dict(data)


@pytest.mark.parametrize(
    ("mutator", "match"),
    [
        (
            lambda data: _summary(data).pop("hypothesis_count"),
            "missing keys",
        ),
        (
            lambda data: _summary(data).__setitem__("extra", 1),
            "unexpected keys",
        ),
        (
            lambda data: _summary(data).__setitem__(
                "hypothesis_count", "4"
            ),
            "hypothesis_count must be an int",
        ),
        (
            lambda data: _summary(data).__setitem__(
                "hypothesis_count", True
            ),
            "hypothesis_count must be an int",
        ),
        (
            lambda data: _summary(data).__setitem__(
                "hypothesis_count", -1
            ),
            "non-negative",
        ),
        (
            lambda data: _summary(data).__setitem__(
                "supported_by_evidence_count", 2
            ),
            "status counts",
        ),
        (
            lambda data: _summary(data).__setitem__(
                "evidence_association_count", 8
            ),
            "role association counts",
        ),
        (
            lambda data: _summary(data).__setitem__(
                "ranking_status", "bogus"
            ),
            "RankingStatus",
        ),
        (
            lambda data: _summary(data).__setitem__(
                "ranking_status", 123
            ),
            "must be a string",
        ),
        (
            lambda data: _summary(data).__setitem__(
                "leader_ids", "hyp-supported"
            ),
            "leader_ids must be a list",
        ),
        (
            lambda data: _summary(data).__setitem__(
                "leader_ids", [123]
            ),
            "must be a string",
        ),
        (
            lambda data: _summary(data).__setitem__(
                "leader_ids", [" hyp-supported"]
            ),
            "canonical string",
        ),
        (
            lambda data: _summary(data).__setitem__(
                "leader_ids", []
            ),
            "leader_ids",
        ),
        (
            lambda data: _summary(data).__setitem__(
                "leader_ids", ["hyp-conflicting"]
            ),
            "summary leader_ids must match",
        ),
    ],
)
def test_report_from_dict_rejects_bad_summary(
    mutator, match: str
) -> None:
    data = _mutated(mutator)
    with pytest.raises(ReportSerializationError, match=match):
        report_from_dict(data)


@pytest.mark.parametrize(
    ("mutator", "match"),
    [
        (
            lambda data: _ranking_explanation(data).pop("rankings"),
            "missing keys",
        ),
        (
            lambda data: _ranking_explanation(data).__setitem__("extra", 1),
            "unexpected keys",
        ),
        (
            lambda data: _ranking_explanation(data).__setitem__(
                "ranking_status", "bogus"
            ),
            "RankingStatus",
        ),
        (
            lambda data: _ranking_explanation(data).__setitem__(
                "ranking_status", 1
            ),
            "must be a string",
        ),
        (
            lambda data: _ranking_explanation(data).__setitem__(
                "leader_ids", "hyp-supported"
            ),
            "leader_ids must be a list",
        ),
        (
            lambda data: _ranking_explanation(data).__setitem__(
                "leader_ids", [" hyp-supported"]
            ),
            "canonical string",
        ),
        (
            lambda data: _ranking_explanation(data).__setitem__(
                "leader_ids", ["hyp-contradicted"]
            ),
            "leader_ids",
        ),
        (
            lambda data: _ranking_explanation(data).__setitem__(
                "rankings", {}
            ),
            "rankings must be a list",
        ),
        (
            lambda data: _ranking_item(data, "hyp-supported").pop("rank"),
            "missing keys",
        ),
        (
            lambda data: _ranking_item(data, "hyp-supported").__setitem__(
                "extra", 1
            ),
            "unexpected keys",
        ),
        (
            lambda data: _ranking_item(data, "hyp-supported").__setitem__(
                "hypothesis_id", 123
            ),
            "hypothesis_id must be a string",
        ),
        (
            lambda data: _ranking_item(data, "hyp-supported").__setitem__(
                "rank", "1"
            ),
            "rank must be an int",
        ),
        (
            lambda data: _ranking_item(data, "hyp-supported").__setitem__(
                "rank", True
            ),
            "rank must be an int",
        ),
        (
            lambda data: _ranking_item(data, "hyp-supported").__setitem__(
                "rank", 0
            ),
            "invalid ranking",
        ),
        (
            lambda data: _ranking_item(data, "hyp-supported").__setitem__(
                "comparative_score", "1"
            ),
            "comparative_score must be an int",
        ),
        (
            lambda data: _ranking_item(data, "hyp-supported").__setitem__(
                "comparative_score", True
            ),
            "comparative_score must be an int",
        ),
        (
            lambda data: _ranking_item(data, "hyp-supported").__setitem__(
                "status", "bogus"
            ),
            "ReasoningStatus",
        ),
        (
            lambda data: _ranking_item(data, "hyp-supported").__setitem__(
                "status", 1
            ),
            "must be a string",
        ),
        (
            lambda data: _ranking_item(data, "hyp-supported").__setitem__(
                "tied", 1
            ),
            "tied must be a bool",
        ),
        (
            lambda data: _ranking_item(data, "hyp-supported").__setitem__(
                "tied", "false"
            ),
            "tied must be a bool",
        ),
        (
            lambda data: _ranking_item(data, "hyp-supported").__setitem__(
                "tied", True
            ),
            "tied flag",
        ),
        (
            lambda data: _ranking_explanation(data).__setitem__(
                "rankings",
                list(reversed(_ranking_explanation(data)["rankings"])),
            ),
            "ordered by descending comparative_score",
        ),
        (
            lambda data: _ranking_item(data, "hyp-supported").__setitem__(
                "status", "contradicted_by_evidence"
            ),
            "each explanation ranking must match",
        ),
        (
            lambda data: _ranking_explanation(data).__setitem__(
                "rankings",
                [
                    item
                    for item in _ranking_explanation(data)["rankings"]
                    if item["hypothesis_id"] != "hyp-contradicted"
                ],
            ),
            "exactly one ranking entry per",
        ),
    ],
)
def test_report_from_dict_rejects_bad_ranking(
    mutator, match: str
) -> None:
    data = _mutated(mutator)
    with pytest.raises(ReportSerializationError, match=match):
        report_from_dict(data)


@pytest.mark.parametrize(
    ("mutator", "match"),
    [
        (
            lambda data: data.__setitem__("explanations", {}),
            "explanations must be a list",
        ),
        (
            lambda data: data["explanations"].append("not-an-object"),
            "must be a JSON object",
        ),
        (
            lambda data: _explanation(data, "hyp-supported").pop(
                "description"
            ),
            "missing keys",
        ),
        (
            lambda data: _explanation(data, "hyp-supported").__setitem__(
                "extra", 1
            ),
            "unexpected keys",
        ),
        (
            lambda data: _explanation(data, "hyp-supported").__setitem__(
                "hypothesis_id", 123
            ),
            "hypothesis_id must be a string",
        ),
        (
            lambda data: _explanation(data, "hyp-supported").__setitem__(
                "hypothesis_id", ""
            ),
            "canonical string",
        ),
        (
            lambda data: _explanation(data, "hyp-supported").__setitem__(
                "hypothesis_id", " hyp-supported"
            ),
            "canonical string",
        ),
        (
            lambda data: _explanation(data, "hyp-supported").__setitem__(
                "description", 123
            ),
            "description must be a string",
        ),
        (
            lambda data: _explanation(data, "hyp-supported").__setitem__(
                "description", " padded "
            ),
            "canonical string",
        ),
        (
            lambda data: _explanation(data, "hyp-supported").__setitem__(
                "category", 123
            ),
            "category must be a string or null",
        ),
        (
            lambda data: _explanation(data, "hyp-supported").__setitem__(
                "category", " "
            ),
            "canonical string",
        ),
        (
            lambda data: _explanation(data, "hyp-supported").__setitem__(
                "rationale", 123
            ),
            "rationale must be a string or null",
        ),
        (
            lambda data: _explanation(data, "hyp-supported").__setitem__(
                "rationale", " padded "
            ),
            "canonical string",
        ),
        (
            lambda data: _explanation(data, "hyp-supported").__setitem__(
                "hypothesis_status", "bogus"
            ),
            "HypothesisStatus",
        ),
        (
            lambda data: _explanation(data, "hyp-supported").__setitem__(
                "hypothesis_status", 1
            ),
            "must be a string",
        ),
        (
            lambda data: _explanation(data, "hyp-supported").__setitem__(
                "hypothesis_status", "contradicted"
            ),
            "inconsistent",
        ),
        (
            lambda data: _explanation(data, "hyp-supported").__setitem__(
                "reasoning_status", "bogus"
            ),
            "ReasoningStatus",
        ),
        (
            lambda data: _explanation(data, "hyp-supported").__setitem__(
                "reasoning_status", "conflicting_evidence"
            ),
            "status must be",
        ),
        (
            lambda data: _explanation(data, "hyp-supported").__setitem__(
                "comparative_score", "1"
            ),
            "comparative_score must be an int",
        ),
        (
            lambda data: _explanation(data, "hyp-supported").__setitem__(
                "comparative_score", True
            ),
            "comparative_score must be an int",
        ),
        (
            lambda data: _explanation(data, "hyp-supported").__setitem__(
                "comparative_score", 99
            ),
            "comparative_score must equal",
        ),
        (
            lambda data: _explanation(data, "hyp-supported").__setitem__(
                "rank", "1"
            ),
            "rank must be an int",
        ),
        (
            lambda data: _explanation(data, "hyp-supported").__setitem__(
                "rank", True
            ),
            "rank must be an int",
        ),
        (
            lambda data: _explanation(data, "hyp-supported").__setitem__(
                "rank", 0
            ),
            "rank must be positive",
        ),
        (
            lambda data: _explanation(data, "hyp-supported").__setitem__(
                "rank", 2
            ),
            "each explanation ranking must match",
        ),
        (
            lambda data: _explanation(data, "hyp-supported").__setitem__(
                "tied", 1
            ),
            "tied must be a bool",
        ),
        (
            lambda data: _explanation(data, "hyp-supported").__setitem__(
                "tied", "false"
            ),
            "tied must be a bool",
        ),
        (
            lambda data: _explanation(data, "hyp-supported").__setitem__(
                "tied", True
            ),
            "each explanation ranking must match",
        ),
        (
            lambda data: _explanation(data, "hyp-supported").__setitem__(
                "evidence", {}
            ),
            "evidence must be a list",
        ),
        (
            lambda data: _explanation(data, "hyp-supported")[
                "evidence"
            ].append("not-an-object"),
            "must be a JSON object",
        ),
        (
            lambda data: _evidence_item(
                data, "hyp-supported", 0
            ).pop("source"),
            "missing keys",
        ),
        (
            lambda data: _evidence_item(
                data, "hyp-supported", 0
            ).__setitem__("extra", 1),
            "unexpected keys",
        ),
        (
            lambda data: _evidence_item(
                data, "hyp-supported", 0
            ).__setitem__("evidence_id", 123),
            "evidence_id must be a string",
        ),
        (
            lambda data: _evidence_item(
                data, "hyp-supported", 0
            ).__setitem__("evidence_id", ""),
            "canonical string",
        ),
        (
            lambda data: _evidence_item(
                data, "hyp-supported", 0
            ).__setitem__("evidence_id", " ev-shared"),
            "canonical string",
        ),
        (
            lambda data: _evidence_item(
                data, "hyp-supported", 0
            ).__setitem__("evidence_type", 123),
            "evidence_type must be a string",
        ),
        (
            lambda data: _evidence_item(
                data, "hyp-supported", 0
            ).__setitem__("evidence_type", " log "),
            "canonical string",
        ),
        (
            lambda data: _evidence_item(
                data, "hyp-supported", 0
            ).__setitem__("content", 123),
            "content must be a string",
        ),
        (
            lambda data: _evidence_item(
                data, "hyp-supported", 0
            ).__setitem__("content", " padded "),
            "canonical string",
        ),
        (
            lambda data: _evidence_item(
                data, "hyp-supported", 0
            ).__setitem__("content", "!!! --- ???"),
            "invalid evidence association",
        ),
        (
            lambda data: _evidence_item(
                data, "hyp-supported", 0
            ).__setitem__("content", "a" * 10_001),
            "invalid evidence association",
        ),
        (
            lambda data: _evidence_item(
                data, "hyp-supported", 0
            ).__setitem__("source", 123),
            "source must be a string",
        ),
        (
            lambda data: _evidence_item(
                data, "hyp-supported", 0
            ).__setitem__("source", " padded "),
            "canonical string",
        ),
        (
            lambda data: _evidence_item(
                data, "hyp-supported", 0
            ).__setitem__("role", "bogus"),
            "EvidenceRole",
        ),
        (
            lambda data: _evidence_item(
                data, "hyp-supported", 0
            ).__setitem__("role", 1),
            "must be a string",
        ),
        (
            lambda data: _evidence_item(
                data, "hyp-supported", 0
            ).__setitem__("position", "0"),
            "position must be an int",
        ),
        (
            lambda data: _evidence_item(
                data, "hyp-supported", 0
            ).__setitem__("position", True),
            "position must be an int",
        ),
        (
            lambda data: _evidence_item(
                data, "hyp-supported", 0
            ).__setitem__("position", -1),
            "position must be non-negative",
        ),
        (
            lambda data: _evidence_item(
                data, "hyp-supported", 0
            ).__setitem__("position", 1),
            "positions must match",
        ),
        (
            lambda data: _evidence_item(
                data, "hyp-supported", 0
            ).__setitem__("contribution", "1"),
            "contribution must be an int",
        ),
        (
            lambda data: _evidence_item(
                data, "hyp-supported", 0
            ).__setitem__("contribution", True),
            "contribution must be an int",
        ),
        (
            lambda data: _evidence_item(
                data, "hyp-supported", 0
            ).__setitem__("contribution", 0),
            "contribution for role",
        ),
        (
            lambda data: _evidence_item(
                data, "hyp-supported", 0
            ).__setitem__("evidence_id", "ev-context"),
            "references evidence",
        ),
    ],
)
def test_report_from_dict_rejects_bad_explanations(
    mutator, match: str
) -> None:
    data = _mutated(mutator)
    with pytest.raises(ReportSerializationError, match=match):
        report_from_dict(data)


def test_report_from_dict_rejects_duplicate_or_out_of_order_explanations() -> (
    None
):
    duplicate = _mutated(lambda data: None)
    explanations = duplicate["explanations"]
    assert isinstance(explanations, list)
    explanations[1]["hypothesis_id"] = explanations[0]["hypothesis_id"]
    with pytest.raises(
        ReportSerializationError, match="duplicate hypothesis IDs"
    ):
        report_from_dict(duplicate)

    out_of_order = _mutated(lambda data: None)
    explanations = out_of_order["explanations"]
    assert isinstance(explanations, list)
    explanations.reverse()
    with pytest.raises(
        ReportSerializationError, match="ordered by ascending hypothesis_id"
    ):
        report_from_dict(out_of_order)


def test_report_from_dict_rejects_tampered_top_level_consistency() -> None:
    wrong_methodology = _mutated(
        lambda data: data.__setitem__("methodology", "other")
    )
    with pytest.raises(ReportSerializationError, match="methodology"):
        report_from_dict(wrong_methodology)

    wrong_summary_leader = _mutated(
        lambda data: _summary(data).__setitem__(
            "leader_ids", ["hyp-conflicting"]
        )
    )
    with pytest.raises(
        ReportSerializationError, match="summary leader_ids must match"
    ):
        report_from_dict(wrong_summary_leader)


# ---------------------------------------------------------------------------
# Malformed JSON payloads
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "payload",
    [
        "",
        "{",
        "not json",
        "[]",
        "null",
        "123",
        '"just a string"',
    ],
)
def test_report_from_json_rejects_malformed_json(payload: str) -> None:
    with pytest.raises(ReportSerializationError):
        report_from_json(payload)


def test_report_from_json_rejects_duplicate_keys_and_non_finite_numbers() -> (
    None
):
    duplicate_top = (
        '{"schema": "fuckkit.root_cause.report", '
        '"schema": "fuckkit.root_cause.report"}'
    )
    with pytest.raises(
        ReportSerializationError, match="duplicate JSON object key"
    ):
        report_from_json(duplicate_top)

    payload = report_to_json(_rich_report())
    assert '"hypothesis_count": 4' in payload
    duplicate_nested = payload.replace(
        '"hypothesis_count": 4',
        '"hypothesis_count": 4, "hypothesis_count": 4',
        1,
    )
    assert duplicate_nested != payload
    with pytest.raises(
        ReportSerializationError, match="duplicate JSON object key"
    ):
        report_from_json(duplicate_nested)

    nan_payload = payload.replace(
        '"schema_version": 1', '"schema_version": NaN', 1
    )
    assert nan_payload != payload
    with pytest.raises(ReportSerializationError, match="non-finite"):
        report_from_json(nan_payload)

    infinity_payload = payload.replace(
        '"schema_version": 1', '"schema_version": Infinity', 1
    )
    with pytest.raises(ReportSerializationError, match="non-finite"):
        report_from_json(infinity_payload)

    with pytest.raises(ReportSerializationError):
        report_from_json(payload + " trailing")


def test_report_from_json_applies_same_strict_validation() -> None:
    data = report_to_dict(_rich_report())
    summary = _summary(data)
    summary["hypothesis_count"] = 999
    payload = json.dumps(data)
    with pytest.raises(ReportSerializationError, match="status counts"):
        report_from_json(payload)
