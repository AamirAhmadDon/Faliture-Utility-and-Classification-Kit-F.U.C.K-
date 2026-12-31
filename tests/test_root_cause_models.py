"""Tests for the Sprint 9 root-cause data models and validation."""

from __future__ import annotations

from dataclasses import FrozenInstanceError

import pytest

from fuckkit import (
    DuplicateEvidenceReferenceError,
    Evidence,
    EvidenceRole,
    EvidenceType,
    FailureCategory,
    FailureRecord,
    HypothesisEvidence,
    HypothesisStatus,
    InvalidEvidenceError,
    InvalidHypothesisError,
    RootCauseHypothesis,
)
from fuckkit.validation import MAX_DESCRIPTION_LENGTH


def _evidence(
    evidence_id: str = "ev-1",
    *,
    evidence_type: str | EvidenceType = EvidenceType.OBSERVATION,
    content: str = "Pump temperature reached 92 C",
    source: str = "sensor log",
) -> Evidence:
    return Evidence(
        evidence_id=evidence_id,
        evidence_type=evidence_type,
        content=content,
        source=source,
    )


def _link(
    evidence: Evidence | None = None,
    role: EvidenceRole = EvidenceRole.SUPPORTS,
) -> HypothesisEvidence:
    return HypothesisEvidence(
        evidence=evidence if evidence is not None else _evidence(),
        role=role,
    )


def _hypothesis(
    *,
    hypothesis_id: str = "hyp-1",
    description: str = "Cooling pump failure caused overheating",
    category: str | None = "thermal",
    status: HypothesisStatus = HypothesisStatus.UNASSESSED,
    evidence: tuple[HypothesisEvidence, ...] = (),
    rationale: str | None = None,
) -> RootCauseHypothesis:
    return RootCauseHypothesis(
        hypothesis_id=hypothesis_id,
        description=description,
        category=category,
        status=status,
        evidence=evidence,
        rationale=rationale,
    )


# ---------------------------------------------------------------------------
# Enumerations
# ---------------------------------------------------------------------------


def test_evidence_type_builtin_values() -> None:
    assert tuple(value.value for value in EvidenceType) == (
        "observation",
        "symptom",
        "log",
        "metric",
        "error_message",
        "configuration",
        "trace",
        "test_result",
        "other",
    )
    assert EvidenceType.LOG == "log"
    assert EvidenceType.SYMPTOM.value == "symptom"


def test_evidence_role_values() -> None:
    assert tuple(role.value for role in EvidenceRole) == (
        "supports",
        "contradicts",
        "contextual",
    )
    assert EvidenceRole.SUPPORTS == "supports"


def test_hypothesis_status_values_exclude_unjustified_confirmation() -> None:
    assert tuple(status.value for status in HypothesisStatus) == (
        "unassessed",
        "supported",
        "contradicted",
        "insufficient_evidence",
        "conflicting_evidence",
    )
    assert not hasattr(HypothesisStatus, "CONFIRMED")
    assert not hasattr(HypothesisStatus, "REJECTED")


# ---------------------------------------------------------------------------
# Evidence
# ---------------------------------------------------------------------------


def test_evidence_normalizes_fields_and_preserves_provenance() -> None:
    evidence = Evidence(
        evidence_id="  ev-log-1  ",
        evidence_type=EvidenceType.LOG,
        content="  Pump P-17 reported a seal leak.\n",
        source="  pump-controller.log  ",
    )

    assert evidence.evidence_id == "ev-log-1"
    assert evidence.evidence_type == EvidenceType.LOG
    assert type(evidence.evidence_type) is str
    assert evidence.content == "Pump P-17 reported a seal leak."
    assert evidence.source == "pump-controller.log"


def test_evidence_accepts_custom_type_and_other() -> None:
    custom = _evidence(evidence_type="  thermal_camera_reading  ")
    other = _evidence(evidence_type=EvidenceType.OTHER)

    assert custom.evidence_type == "thermal_camera_reading"
    assert other.evidence_type == "other"


def test_evidence_preserves_internal_content_and_matches_existing_validation() -> None:
    raw = "  Line one: pressure=4.2 bar\n\tLine two: valve closed  "
    evidence = Evidence(
        evidence_id="ev-2",
        evidence_type=EvidenceType.METRIC,
        content=raw,
        source="operator report",
    )
    record = FailureRecord.from_description(raw)

    assert evidence.content == record.validated_description
    assert "\n\tLine two" in evidence.content


def test_evidence_accepts_maximum_description_length() -> None:
    evidence = _evidence(content="a" * MAX_DESCRIPTION_LENGTH)

    assert len(evidence.content) == MAX_DESCRIPTION_LENGTH


@pytest.mark.parametrize("field_name", ["evidence_id", "source"])
@pytest.mark.parametrize("value", ["", "   ", "\t\n"])
def test_evidence_rejects_empty_identity_or_source(
    field_name: str, value: str
) -> None:
    arguments: dict[str, object] = {
        "evidence_id": "ev-1",
        "evidence_type": "observation",
        "content": "Observed symptom",
        "source": "operator report",
    }
    arguments[field_name] = value

    with pytest.raises(InvalidEvidenceError):
        Evidence(**arguments)  # type: ignore[arg-type]


@pytest.mark.parametrize("field_name", ["evidence_id", "source"])
@pytest.mark.parametrize("value", [123, None, True, b"bytes"])
def test_evidence_rejects_non_string_identity_or_source(
    field_name: str, value: object
) -> None:
    arguments: dict[str, object] = {
        "evidence_id": "ev-1",
        "evidence_type": "observation",
        "content": "Observed symptom",
        "source": "operator report",
    }
    arguments[field_name] = value

    with pytest.raises(TypeError):
        Evidence(**arguments)  # type: ignore[arg-type]


@pytest.mark.parametrize("value", ["", "   ", "\t\n"])
def test_evidence_rejects_empty_evidence_type(value: str) -> None:
    with pytest.raises(InvalidEvidenceError):
        _evidence(evidence_type=value)


@pytest.mark.parametrize("value", [123, None, True, b"log"])
def test_evidence_rejects_non_string_evidence_type(value: object) -> None:
    with pytest.raises(TypeError):
        _evidence(evidence_type=value)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "content",
    [
        "",
        "   \n\t",
        "!!! --- ???",
        "a" * (MAX_DESCRIPTION_LENGTH + 1),
    ],
)
def test_evidence_rejects_invalid_content(content: str) -> None:
    with pytest.raises(InvalidEvidenceError):
        _evidence(content=content)


@pytest.mark.parametrize("content", [123, None, True, b"text"])
def test_evidence_rejects_non_string_content(content: object) -> None:
    with pytest.raises(TypeError):
        _evidence(content=content)  # type: ignore[arg-type]


def test_evidence_is_immutable_hashable_and_value_equal() -> None:
    first = _evidence(evidence_id="ev-1", content="Same observation")
    second = _evidence(evidence_id="  ev-1 ", content="  Same observation  ")

    assert first == second
    assert hash(first) == hash(second)
    with pytest.raises(FrozenInstanceError):
        first.evidence_id = "changed"  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        first.content = "changed"  # type: ignore[misc]
    assert first.evidence_id == "ev-1"


# ---------------------------------------------------------------------------
# HypothesisEvidence association
# ---------------------------------------------------------------------------


def test_hypothesis_evidence_exposes_role_and_evidence_identity() -> None:
    evidence = _evidence(evidence_id="ev-role")
    link = HypothesisEvidence(evidence=evidence, role=EvidenceRole.CONTRADICTS)

    assert link.evidence is evidence
    assert link.evidence_id == "ev-role"
    assert link.role is EvidenceRole.CONTRADICTS
    assert link == HypothesisEvidence(
        evidence=evidence, role=EvidenceRole.CONTRADICTS
    )
    assert hash(link) == hash(
        HypothesisEvidence(evidence=evidence, role=EvidenceRole.CONTRADICTS)
    )


def test_hypothesis_evidence_is_immutable() -> None:
    link = _link()

    with pytest.raises(FrozenInstanceError):
        link.role = EvidenceRole.CONTRADICTS  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        link.evidence = _evidence("ev-2")  # type: ignore[misc]


@pytest.mark.parametrize("evidence", [None, "evidence", 123])
def test_hypothesis_evidence_rejects_non_evidence(evidence: object) -> None:
    with pytest.raises(TypeError, match="evidence must be an Evidence"):
        HypothesisEvidence(
            evidence=evidence,  # type: ignore[arg-type]
            role=EvidenceRole.SUPPORTS,
        )


@pytest.mark.parametrize("role", [None, "supports", 123])
def test_hypothesis_evidence_requires_evidence_role(role: object) -> None:
    with pytest.raises(TypeError, match="role must be an EvidenceRole"):
        HypothesisEvidence(
            evidence=_evidence(),
            role=role,  # type: ignore[arg-type]
        )


# ---------------------------------------------------------------------------
# RootCauseHypothesis
# ---------------------------------------------------------------------------


def test_hypothesis_minimal_defaults_are_explicitly_unassessed() -> None:
    hypothesis = RootCauseHypothesis(
        hypothesis_id="  hyp-1  ",
        description="  Cooling pump failure caused overheating  ",
    )

    assert hypothesis.hypothesis_id == "hyp-1"
    assert hypothesis.description == "Cooling pump failure caused overheating"
    assert hypothesis.category is None
    assert hypothesis.status is HypothesisStatus.UNASSESSED
    assert hypothesis.evidence == ()
    assert hypothesis.rationale is None
    assert hypothesis.supporting_evidence == ()
    assert hypothesis.contradicting_evidence == ()
    assert hypothesis.contextual_evidence == ()


def test_hypothesis_normalizes_and_exposes_all_fields() -> None:
    support = _link(_evidence("ev-1"), EvidenceRole.SUPPORTS)
    contradiction = _link(_evidence("ev-2"), EvidenceRole.CONTRADICTS)
    context = _link(_evidence("ev-3"), EvidenceRole.CONTEXTUAL)
    hypothesis = _hypothesis(
        hypothesis_id="  hyp-conflict  ",
        description="  Cause description  ",
        category="  thermal_runaway  ",
        status=HypothesisStatus.CONFLICTING_EVIDENCE,
        evidence=(support, contradiction, context),
        rationale="  Evidence is mixed.  ",
    )

    assert hypothesis.hypothesis_id == "hyp-conflict"
    assert hypothesis.description == "Cause description"
    assert hypothesis.category == "thermal_runaway"
    assert hypothesis.status is HypothesisStatus.CONFLICTING_EVIDENCE
    assert hypothesis.evidence == (support, contradiction, context)
    assert hypothesis.rationale == "Evidence is mixed."
    assert hypothesis.supporting_evidence == (support.evidence,)
    assert hypothesis.contradicting_evidence == (contradiction.evidence,)
    assert hypothesis.contextual_evidence == (context.evidence,)


def test_hypothesis_category_is_not_restricted_to_failure_category() -> None:
    hypothesis = _hypothesis(category="custom_causal_category")

    assert hypothesis.category == "custom_causal_category"
    assert all(
        hypothesis.category != category.value for category in FailureCategory
    )


@pytest.mark.parametrize(
    ("roles", "status"),
    [
        ((), HypothesisStatus.UNASSESSED),
        ((), HypothesisStatus.INSUFFICIENT_EVIDENCE),
        ((EvidenceRole.CONTEXTUAL,), HypothesisStatus.UNASSESSED),
        ((EvidenceRole.CONTEXTUAL,), HypothesisStatus.INSUFFICIENT_EVIDENCE),
        ((EvidenceRole.SUPPORTS,), HypothesisStatus.UNASSESSED),
        ((EvidenceRole.SUPPORTS,), HypothesisStatus.SUPPORTED),
        (
            (EvidenceRole.SUPPORTS, EvidenceRole.CONTEXTUAL),
            HypothesisStatus.SUPPORTED,
        ),
        ((EvidenceRole.CONTRADICTS,), HypothesisStatus.UNASSESSED),
        ((EvidenceRole.CONTRADICTS,), HypothesisStatus.CONTRADICTED),
        (
            (EvidenceRole.CONTRADICTS, EvidenceRole.CONTEXTUAL),
            HypothesisStatus.CONTRADICTED,
        ),
        (
            (EvidenceRole.SUPPORTS, EvidenceRole.CONTRADICTS),
            HypothesisStatus.CONFLICTING_EVIDENCE,
        ),
        (
            (
                EvidenceRole.CONTEXTUAL,
                EvidenceRole.SUPPORTS,
                EvidenceRole.CONTRADICTS,
            ),
            HypothesisStatus.UNASSESSED,
        ),
        (
            (
                EvidenceRole.CONTEXTUAL,
                EvidenceRole.SUPPORTS,
                EvidenceRole.CONTRADICTS,
            ),
            HypothesisStatus.CONFLICTING_EVIDENCE,
        ),
    ],
)
def test_hypothesis_accepts_consistent_status_and_evidence(
    roles: tuple[EvidenceRole, ...],
    status: HypothesisStatus,
) -> None:
    evidence = tuple(
        _link(_evidence(f"ev-{index}"), role)
        for index, role in enumerate(roles)
    )
    hypothesis = _hypothesis(evidence=evidence, status=status)

    assert hypothesis.evidence == evidence
    assert hypothesis.status is status


_INCONSISTENT_CASES = [
    ((), HypothesisStatus.SUPPORTED),
    ((), HypothesisStatus.CONTRADICTED),
    ((), HypothesisStatus.CONFLICTING_EVIDENCE),
    ((EvidenceRole.CONTEXTUAL,), HypothesisStatus.SUPPORTED),
    ((EvidenceRole.CONTEXTUAL,), HypothesisStatus.CONTRADICTED),
    ((EvidenceRole.CONTEXTUAL,), HypothesisStatus.CONFLICTING_EVIDENCE),
    ((EvidenceRole.SUPPORTS,), HypothesisStatus.CONTRADICTED),
    ((EvidenceRole.SUPPORTS,), HypothesisStatus.INSUFFICIENT_EVIDENCE),
    ((EvidenceRole.SUPPORTS,), HypothesisStatus.CONFLICTING_EVIDENCE),
    ((EvidenceRole.CONTRADICTS,), HypothesisStatus.SUPPORTED),
    ((EvidenceRole.CONTRADICTS,), HypothesisStatus.INSUFFICIENT_EVIDENCE),
    ((EvidenceRole.CONTRADICTS,), HypothesisStatus.CONFLICTING_EVIDENCE),
    (
        (EvidenceRole.SUPPORTS, EvidenceRole.CONTRADICTS),
        HypothesisStatus.SUPPORTED,
    ),
    (
        (EvidenceRole.SUPPORTS, EvidenceRole.CONTRADICTS),
        HypothesisStatus.CONTRADICTED,
    ),
    (
        (EvidenceRole.SUPPORTS, EvidenceRole.CONTRADICTS),
        HypothesisStatus.INSUFFICIENT_EVIDENCE,
    ),
]


@pytest.mark.parametrize(("roles", "status"), _INCONSISTENT_CASES)
def test_hypothesis_rejects_inconsistent_status_and_evidence(
    roles: tuple[EvidenceRole, ...],
    status: HypothesisStatus,
) -> None:
    evidence = tuple(
        _link(_evidence(f"ev-{index}"), role)
        for index, role in enumerate(roles)
    )

    with pytest.raises(InvalidHypothesisError, match="inconsistent"):
        _hypothesis(evidence=evidence, status=status)


@pytest.mark.parametrize("field_name", ["hypothesis_id", "description"])
@pytest.mark.parametrize("value", ["", "   \t\n"])
def test_hypothesis_rejects_empty_required_text(
    field_name: str, value: str
) -> None:
    arguments: dict[str, object] = {
        "hypothesis_id": "hyp-1",
        "description": "Potential cause",
    }
    arguments[field_name] = value

    with pytest.raises(InvalidHypothesisError):
        RootCauseHypothesis(**arguments)  # type: ignore[arg-type]


@pytest.mark.parametrize("field_name", ["hypothesis_id", "description"])
@pytest.mark.parametrize("value", [123, None, True, b"text"])
def test_hypothesis_rejects_non_string_required_text(
    field_name: str, value: object
) -> None:
    arguments: dict[str, object] = {
        "hypothesis_id": "hyp-1",
        "description": "Potential cause",
    }
    arguments[field_name] = value

    with pytest.raises(TypeError):
        RootCauseHypothesis(**arguments)  # type: ignore[arg-type]


@pytest.mark.parametrize("field_name", ["category", "rationale"])
@pytest.mark.parametrize("value", ["", "   \n\t"])
def test_hypothesis_rejects_empty_optional_text(
    field_name: str, value: str
) -> None:
    with pytest.raises(InvalidHypothesisError):
        _hypothesis(**{field_name: value})


@pytest.mark.parametrize("field_name", ["category", "rationale"])
@pytest.mark.parametrize("value", [123, True, b"text"])
def test_hypothesis_rejects_non_string_optional_text(
    field_name: str, value: object
) -> None:
    with pytest.raises(TypeError):
        _hypothesis(**{field_name: value})  # type: ignore[arg-type]


@pytest.mark.parametrize("value", [None, "supported", 1])
def test_hypothesis_requires_hypothesis_status_enum(value: object) -> None:
    with pytest.raises(TypeError, match="status must be a HypothesisStatus"):
        _hypothesis(status=value)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "value",
    [
        [],
        [_link()],
        (_evidence(),),
        "evidence",
        None,
    ],
)
def test_hypothesis_requires_tuple_of_hypothesis_evidence(
    value: object,
) -> None:
    with pytest.raises(
        TypeError,
        match="evidence must be a tuple of HypothesisEvidence",
    ):
        _hypothesis(evidence=value)  # type: ignore[arg-type]


def test_hypothesis_rejects_duplicate_evidence_reference_same_role() -> None:
    evidence = _evidence("ev-duplicate")
    link = _link(evidence, EvidenceRole.SUPPORTS)

    with pytest.raises(
        DuplicateEvidenceReferenceError,
        match="references evidence 'ev-duplicate' more than once",
    ):
        _hypothesis(evidence=(link, link), status=HypothesisStatus.SUPPORTED)


def test_hypothesis_rejects_duplicate_evidence_reference_across_roles() -> None:
    evidence = _evidence("ev-duplicate")
    support = _link(evidence, EvidenceRole.SUPPORTS)
    contradiction = _link(evidence, EvidenceRole.CONTRADICTS)

    with pytest.raises(DuplicateEvidenceReferenceError):
        _hypothesis(
            evidence=(support, contradiction),
            status=HypothesisStatus.CONFLICTING_EVIDENCE,
        )


def test_hypothesis_rejects_duplicate_id_even_with_different_evidence_fields() -> None:
    first = _evidence("ev-same", content="First observation")
    second = _evidence(
        "ev-same", content="Different observation", source="different source"
    )
    links = (
        _link(first, EvidenceRole.SUPPORTS),
        _link(second, EvidenceRole.CONTRADICTS),
    )

    with pytest.raises(DuplicateEvidenceReferenceError):
        _hypothesis(evidence=links)


def test_same_evidence_may_be_reused_across_different_hypotheses() -> None:
    evidence = _evidence("ev-shared")
    support = _link(evidence, EvidenceRole.SUPPORTS)
    contradiction = _link(evidence, EvidenceRole.CONTRADICTS)

    first = _hypothesis(
        hypothesis_id="hyp-1",
        evidence=(support,),
        status=HypothesisStatus.SUPPORTED,
    )
    second = _hypothesis(
        hypothesis_id="hyp-2",
        evidence=(contradiction,),
        status=HypothesisStatus.CONTRADICTED,
    )

    assert first.supporting_evidence == (evidence,)
    assert second.contradicting_evidence == (evidence,)


def test_hypothesis_is_immutable_hashable_and_value_equal() -> None:
    support = _link(_evidence("ev-1"), EvidenceRole.SUPPORTS)
    first = _hypothesis(
        hypothesis_id="hyp-1",
        description="Same cause",
        status=HypothesisStatus.SUPPORTED,
        evidence=(support,),
        rationale="Because.",
    )
    second = _hypothesis(
        hypothesis_id="  hyp-1  ",
        description="  Same cause  ",
        status=HypothesisStatus.SUPPORTED,
        evidence=(
            _link(
                _evidence("ev-1"),
                EvidenceRole.SUPPORTS,
            ),
        ),
        rationale="  Because.  ",
    )

    assert first == second
    assert hash(first) == hash(second)
    assert first.supporting_evidence == (support.evidence,)
    with pytest.raises(FrozenInstanceError):
        first.status = HypothesisStatus.CONTRADICTED  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        first.evidence = ()  # type: ignore[misc]
    with pytest.raises(TypeError):
        first.evidence[0] = support  # type: ignore[index]
    with pytest.raises(
        (AttributeError, TypeError),
        match="object has no attribute|does not support item assignment",
    ):
        first.evidence.append(support)  # type: ignore[attr-defined]


def test_hypothesis_missing_evidence_is_explicit() -> None:
    unassessed = _hypothesis()
    insufficient = _hypothesis(status=HypothesisStatus.INSUFFICIENT_EVIDENCE)

    assert unassessed.status is HypothesisStatus.UNASSESSED
    assert insufficient.status is HypothesisStatus.INSUFFICIENT_EVIDENCE
    assert insufficient.evidence == ()
    assert insufficient.supporting_evidence == ()
    assert insufficient.contradicting_evidence == ()
