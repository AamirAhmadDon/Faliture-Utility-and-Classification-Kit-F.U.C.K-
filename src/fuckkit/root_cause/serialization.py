"""Explicit standard-library JSON serialization for root-cause reports.

Serialization is intentionally implemented in Sprint 11 because reports are
portable, auditable artifacts intended to be archived or exchanged. The
schema is explicit, versioned, strictly validated on load, and uses only the
standard library :mod:`json` module. Narrative explanation strings are
deterministic derived views and are not stored; structured identities,
associations, statuses, scores, ranks, summary, and limitations are restored
and re-validated so malformed or inconsistent payloads are rejected rather
than coerced.
"""

from __future__ import annotations

import json
from typing import Final

from .enums import EvidenceRole, HypothesisStatus
from .errors import (
    ReportSerializationError,
    RootCauseValidationError,
)
from .models import Evidence, HypothesisEvidence, RootCauseHypothesis
from .reports import (
    REPORT_LIMITATIONS,
    HypothesisExplanation,
    RankingExplanation,
    ReportSummary,
    RootCauseReport,
)
from .results import (
    REASONING_METHODOLOGY,
    EvidenceContribution,
    HypothesisAssessment,
    HypothesisRanking,
    RankingStatus,
    ReasoningStatus,
)

__all__ = [
    "REPORT_SCHEMA",
    "REPORT_SCHEMA_VERSION",
    "report_from_dict",
    "report_from_json",
    "report_to_dict",
    "report_to_json",
]

REPORT_SCHEMA: Final[str] = "fuckkit.root_cause.report"
REPORT_SCHEMA_VERSION: Final[int] = 1

_TOP_KEYS = frozenset(
    {
        "schema",
        "schema_version",
        "methodology",
        "summary",
        "ranking_explanation",
        "explanations",
        "limitations",
    }
)
_SUMMARY_KEYS = frozenset(
    {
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
    }
)
_RANKING_EXPLANATION_KEYS = frozenset(
    {"ranking_status", "leader_ids", "rankings"}
)
_RANKING_KEYS = frozenset(
    {
        "hypothesis_id",
        "rank",
        "comparative_score",
        "status",
        "tied",
    }
)
_EXPLANATION_KEYS = frozenset(
    {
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
    }
)
_EVIDENCE_KEYS = frozenset(
    {
        "evidence_id",
        "evidence_type",
        "content",
        "source",
        "role",
        "position",
        "contribution",
    }
)


def _expect_object(value: object, context: str) -> dict[str, object]:
    if not isinstance(value, dict):
        raise ReportSerializationError(
            f"{context} must be a JSON object, got {type(value).__name__}"
        )
    if not all(isinstance(key, str) for key in value):
        raise ReportSerializationError(f"{context} keys must be strings")
    return value


def _expect_exact_keys(
    mapping: dict[str, object],
    expected: frozenset[str],
    context: str,
) -> None:
    actual = frozenset(mapping)
    if actual == expected:
        return
    missing = sorted(expected - actual)
    unexpected = sorted(actual - expected)
    details: list[str] = []
    if missing:
        details.append(
            "missing keys: "
            + ", ".join(repr(key) for key in missing)
        )
    if unexpected:
        details.append(
            "unexpected keys: "
            + ", ".join(repr(key) for key in unexpected)
        )
    raise ReportSerializationError(
        f"{context} has invalid keys ({'; '.join(details)})"
    )


def _read_str(mapping: dict[str, object], key: str, context: str) -> str:
    value = mapping[key]
    if not isinstance(value, str):
        raise ReportSerializationError(
            f"{context}.{key} must be a string, got "
            f"{type(value).__name__}"
        )
    return value


def _read_canonical_str(
    mapping: dict[str, object], key: str, context: str
) -> str:
    value = _read_str(mapping, key, context)
    if not value or value.strip() != value:
        raise ReportSerializationError(
            f"{context}.{key} must be a non-empty canonical string without "
            "surrounding whitespace"
        )
    return value


def _read_optional_canonical_str(
    mapping: dict[str, object], key: str, context: str
) -> str | None:
    value = mapping[key]
    if value is None:
        return None
    if not isinstance(value, str):
        raise ReportSerializationError(
            f"{context}.{key} must be a string or null, got "
            f"{type(value).__name__}"
        )
    if not value or value.strip() != value:
        raise ReportSerializationError(
            f"{context}.{key} must be a non-empty canonical string or null"
        )
    return value


def _read_int(mapping: dict[str, object], key: str, context: str) -> int:
    value = mapping[key]
    if isinstance(value, bool) or not isinstance(value, int):
        raise ReportSerializationError(
            f"{context}.{key} must be an int, got {type(value).__name__}"
        )
    return value


def _read_bool(mapping: dict[str, object], key: str, context: str) -> bool:
    value = mapping[key]
    if not isinstance(value, bool):
        raise ReportSerializationError(
            f"{context}.{key} must be a bool, got {type(value).__name__}"
        )
    return value


def _read_list(
    mapping: dict[str, object], key: str, context: str
) -> list[object]:
    value = mapping[key]
    if not isinstance(value, list):
        raise ReportSerializationError(
            f"{context}.{key} must be a list, got {type(value).__name__}"
        )
    return value


def _read_enum(
    enum_type: type,
    mapping: dict[str, object],
    key: str,
    context: str,
) -> object:
    raw = mapping[key]
    if not isinstance(raw, str):
        raise ReportSerializationError(
            f"{context}.{key} must be a string, got "
            f"{type(raw).__name__}"
        )
    try:
        return enum_type(raw)
    except ValueError:
        raise ReportSerializationError(
            f"{context}.{key} is not a valid {enum_type.__name__}: "
            f"{raw!r}"
        ) from None


def _read_canonical_string_list(
    mapping: dict[str, object], key: str, context: str
) -> tuple[str, ...]:
    raw_list = _read_list(mapping, key, context)
    values: list[str] = []
    for index, item in enumerate(raw_list):
        if not isinstance(item, str):
            raise ReportSerializationError(
                f"{context}.{key}[{index}] must be a string, got "
                f"{type(item).__name__}"
            )
        if not item or item.strip() != item:
            raise ReportSerializationError(
                f"{context}.{key}[{index}] must be a non-empty canonical "
                "string without surrounding whitespace"
            )
        values.append(item)
    return tuple(values)


def _read_string_list(
    mapping: dict[str, object], key: str, context: str
) -> tuple[str, ...]:
    raw_list = _read_list(mapping, key, context)
    values: list[str] = []
    for index, item in enumerate(raw_list):
        if not isinstance(item, str):
            raise ReportSerializationError(
                f"{context}.{key}[{index}] must be a string, got "
                f"{type(item).__name__}"
            )
        values.append(item)
    return tuple(values)


def _build_evidence_association(
    raw: object,
    hypothesis_id: str,
    context: str,
) -> tuple[HypothesisEvidence, EvidenceContribution]:
    obj = _expect_object(raw, context)
    _expect_exact_keys(obj, _EVIDENCE_KEYS, context)
    evidence_id = _read_canonical_str(obj, "evidence_id", context)
    evidence_type = _read_canonical_str(obj, "evidence_type", context)
    content = _read_canonical_str(obj, "content", context)
    source = _read_canonical_str(obj, "source", context)
    role = _read_enum(EvidenceRole, obj, "role", context)
    position = _read_int(obj, "position", context)
    contribution = _read_int(obj, "contribution", context)

    try:
        evidence = Evidence(
            evidence_id=evidence_id,
            evidence_type=evidence_type,
            content=content,
            source=source,
        )
        if (
            evidence.evidence_id != evidence_id
            or evidence.evidence_type != evidence_type
            or evidence.content != content
            or evidence.source != source
        ):
            raise ReportSerializationError(
                f"{context} contains non-canonical evidence values"
            )
        link = HypothesisEvidence(evidence=evidence, role=role)
        contribution_record = EvidenceContribution(
            hypothesis_id=hypothesis_id,
            evidence=evidence,
            role=role,
            position=position,
            contribution=contribution,
        )
    except ReportSerializationError:
        raise
    except (TypeError, RootCauseValidationError) as exc:
        raise ReportSerializationError(
            f"{context} is an invalid evidence association: {exc}"
        ) from exc
    return link, contribution_record


def _build_explanation(raw: object, context: str) -> HypothesisExplanation:
    obj = _expect_object(raw, context)
    _expect_exact_keys(obj, _EXPLANATION_KEYS, context)
    hypothesis_id = _read_canonical_str(obj, "hypothesis_id", context)
    description = _read_canonical_str(obj, "description", context)
    category = _read_optional_canonical_str(obj, "category", context)
    rationale = _read_optional_canonical_str(obj, "rationale", context)
    hypothesis_status = _read_enum(
        HypothesisStatus, obj, "hypothesis_status", context
    )
    reasoning_status = _read_enum(
        ReasoningStatus, obj, "reasoning_status", context
    )
    comparative_score = _read_int(obj, "comparative_score", context)
    rank = _read_int(obj, "rank", context)
    tied = _read_bool(obj, "tied", context)

    raw_evidence = _read_list(obj, "evidence", context)
    links: list[HypothesisEvidence] = []
    contributions: list[EvidenceContribution] = []
    for index, raw_item in enumerate(raw_evidence):
        link, contribution_record = _build_evidence_association(
            raw_item,
            hypothesis_id,
            f"{context}.evidence[{index}]",
        )
        links.append(link)
        contributions.append(contribution_record)

    try:
        hypothesis = RootCauseHypothesis(
            hypothesis_id=hypothesis_id,
            description=description,
            category=category,
            status=hypothesis_status,
            evidence=tuple(links),
            rationale=rationale,
        )
        if (
            hypothesis.hypothesis_id != hypothesis_id
            or hypothesis.description != description
            or hypothesis.category != category
            or hypothesis.rationale != rationale
        ):
            raise ReportSerializationError(
                f"{context} contains non-canonical hypothesis values"
            )
        assessment = HypothesisAssessment(
            hypothesis=hypothesis,
            status=reasoning_status,
            contributions=tuple(contributions),
            comparative_score=comparative_score,
        )
        ranking = HypothesisRanking(
            hypothesis_id=hypothesis_id,
            rank=rank,
            comparative_score=comparative_score,
            status=reasoning_status,
            tied=tied,
        )
        explanation = HypothesisExplanation(
            assessment=assessment, ranking=ranking
        )
    except ReportSerializationError:
        raise
    except (TypeError, RootCauseValidationError) as exc:
        raise ReportSerializationError(
            f"{context} is an invalid hypothesis explanation: {exc}"
        ) from exc
    return explanation


def _build_ranking_explanation(
    raw: object, context: str
) -> RankingExplanation:
    obj = _expect_object(raw, context)
    _expect_exact_keys(obj, _RANKING_EXPLANATION_KEYS, context)
    ranking_status = _read_enum(
        RankingStatus, obj, "ranking_status", context
    )
    leader_ids = _read_canonical_string_list(obj, "leader_ids", context)
    raw_rankings = _read_list(obj, "rankings", context)
    rankings: list[HypothesisRanking] = []
    for index, raw_item in enumerate(raw_rankings):
        item_context = f"{context}.rankings[{index}]"
        item = _expect_object(raw_item, item_context)
        _expect_exact_keys(item, _RANKING_KEYS, item_context)
        hypothesis_id = _read_canonical_str(
            item, "hypothesis_id", item_context
        )
        rank = _read_int(item, "rank", item_context)
        comparative_score = _read_int(
            item, "comparative_score", item_context
        )
        status = _read_enum(
            ReasoningStatus, item, "status", item_context
        )
        tied = _read_bool(item, "tied", item_context)
        try:
            ranking = HypothesisRanking(
                hypothesis_id=hypothesis_id,
                rank=rank,
                comparative_score=comparative_score,
                status=status,
                tied=tied,
            )
        except (TypeError, RootCauseValidationError) as exc:
            raise ReportSerializationError(
                f"{item_context} is an invalid ranking: {exc}"
            ) from exc
        rankings.append(ranking)

    try:
        return RankingExplanation(
            ranking_status=ranking_status,
            leader_ids=leader_ids,
            rankings=tuple(rankings),
        )
    except (TypeError, RootCauseValidationError) as exc:
        raise ReportSerializationError(
            f"{context} is an invalid ranking explanation: {exc}"
        ) from exc


def _build_summary(raw: object, context: str) -> ReportSummary:
    obj = _expect_object(raw, context)
    _expect_exact_keys(obj, _SUMMARY_KEYS, context)
    ranking_status = _read_enum(
        RankingStatus, obj, "ranking_status", context
    )
    leader_ids = _read_canonical_string_list(obj, "leader_ids", context)
    try:
        return ReportSummary(
            hypothesis_count=_read_int(obj, "hypothesis_count", context),
            supported_by_evidence_count=_read_int(
                obj, "supported_by_evidence_count", context
            ),
            contradicted_by_evidence_count=_read_int(
                obj, "contradicted_by_evidence_count", context
            ),
            insufficient_evidence_count=_read_int(
                obj, "insufficient_evidence_count", context
            ),
            conflicting_evidence_count=_read_int(
                obj, "conflicting_evidence_count", context
            ),
            evidence_association_count=_read_int(
                obj, "evidence_association_count", context
            ),
            supporting_association_count=_read_int(
                obj, "supporting_association_count", context
            ),
            contradicting_association_count=_read_int(
                obj, "contradicting_association_count", context
            ),
            contextual_association_count=_read_int(
                obj, "contextual_association_count", context
            ),
            ranking_status=ranking_status,
            leader_ids=leader_ids,
        )
    except ReportSerializationError:
        raise
    except (TypeError, RootCauseValidationError) as exc:
        raise ReportSerializationError(
            f"{context} is an invalid report summary: {exc}"
        ) from exc


def report_to_dict(report: RootCauseReport) -> dict[str, object]:
    """Convert a report into an explicit JSON-compatible dictionary.

    Object key order and list ordering are deterministic. The returned
    container and every nested container are newly created, so mutating them
    does not affect the immutable report.
    """
    if not isinstance(report, RootCauseReport):
        raise TypeError(
            "report must be a RootCauseReport, got "
            f"{type(report).__name__}"
        )
    summary = report.summary
    ranking_explanation = report.ranking_explanation
    return {
        "schema": REPORT_SCHEMA,
        "schema_version": REPORT_SCHEMA_VERSION,
        "methodology": report.methodology,
        "summary": {
            "hypothesis_count": summary.hypothesis_count,
            "supported_by_evidence_count": (
                summary.supported_by_evidence_count
            ),
            "contradicted_by_evidence_count": (
                summary.contradicted_by_evidence_count
            ),
            "insufficient_evidence_count": (
                summary.insufficient_evidence_count
            ),
            "conflicting_evidence_count": (
                summary.conflicting_evidence_count
            ),
            "evidence_association_count": (
                summary.evidence_association_count
            ),
            "supporting_association_count": (
                summary.supporting_association_count
            ),
            "contradicting_association_count": (
                summary.contradicting_association_count
            ),
            "contextual_association_count": (
                summary.contextual_association_count
            ),
            "ranking_status": summary.ranking_status.value,
            "leader_ids": list(summary.leader_ids),
        },
        "ranking_explanation": {
            "ranking_status": ranking_explanation.ranking_status.value,
            "leader_ids": list(ranking_explanation.leader_ids),
            "rankings": [
                {
                    "hypothesis_id": ranking.hypothesis_id,
                    "rank": ranking.rank,
                    "comparative_score": ranking.comparative_score,
                    "status": ranking.status.value,
                    "tied": ranking.tied,
                }
                for ranking in ranking_explanation.rankings
            ],
        },
        "explanations": [
            {
                "hypothesis_id": explanation.hypothesis_id,
                "description": explanation.description,
                "category": explanation.category,
                "rationale": explanation.rationale,
                "hypothesis_status": (
                    explanation.hypothesis.status.value
                ),
                "reasoning_status": explanation.status.value,
                "comparative_score": explanation.comparative_score,
                "rank": explanation.rank,
                "tied": explanation.tied,
                "evidence": [
                    {
                        "evidence_id": trace.evidence_id,
                        "evidence_type": trace.evidence_type,
                        "content": trace.content,
                        "source": trace.source,
                        "role": trace.role.value,
                        "position": trace.position,
                        "contribution": trace.contribution,
                    }
                    for trace in explanation.evidence_traces
                ],
            }
            for explanation in report.explanations
        ],
        "limitations": list(report.limitations),
    }


def report_from_dict(data: object) -> RootCauseReport:
    """Validate and reconstruct a report from an explicit dictionary.

    Only JSON-compatible values matching the versioned schema are accepted.
    Missing/extra keys, wrong types, non-canonical strings, enum mismatches,
    duplicate entries, inconsistent associations, and inconsistent
    summary/ranking data raise :class:`ReportSerializationError`.
    """
    if not isinstance(data, dict):
        raise TypeError(
            "report data must be a dict, got "
            f"{type(data).__name__}"
        )
    try:
        top = _expect_object(data, "report")
        _expect_exact_keys(top, _TOP_KEYS, "report")
        if _read_str(top, "schema", "report") != REPORT_SCHEMA:
            raise ReportSerializationError(
                f"schema must be {REPORT_SCHEMA!r}"
            )
        version = _read_int(top, "schema_version", "report")
        if version != REPORT_SCHEMA_VERSION:
            raise ReportSerializationError(
                f"schema_version must be {REPORT_SCHEMA_VERSION}, got "
                f"{version}"
            )
        methodology = _read_str(top, "methodology", "report")
        if methodology != REASONING_METHODOLOGY:
            raise ReportSerializationError(
                f"methodology must be {REASONING_METHODOLOGY!r}, got "
                f"{methodology!r}"
            )
        limitations = _read_string_list(top, "limitations", "report")
        if limitations != REPORT_LIMITATIONS:
            raise ReportSerializationError(
                "limitations must match the fixed report limitations"
            )

        summary = _build_summary(top["summary"], "summary")
        ranking_explanation = _build_ranking_explanation(
            top["ranking_explanation"], "ranking_explanation"
        )
        raw_explanations = _read_list(top, "explanations", "report")
        explanations = tuple(
            _build_explanation(
                raw_item, f"explanations[{index}]"
            )
            for index, raw_item in enumerate(raw_explanations)
        )
        return RootCauseReport(
            explanations=explanations,
            ranking_explanation=ranking_explanation,
            summary=summary,
            methodology=methodology,
        )
    except ReportSerializationError:
        raise
    except (TypeError, ValueError, RootCauseValidationError) as exc:
        raise ReportSerializationError(
            f"invalid serialized root-cause report: {exc}"
        ) from exc


def report_to_json(
    report: RootCauseReport, *, indent: int | None = 2
) -> str:
    """Serialize a report to deterministic schema-v1 JSON text."""
    if indent is not None:
        if isinstance(indent, bool) or not isinstance(indent, int):
            raise TypeError(
                "indent must be an int or None, got "
                f"{type(indent).__name__}"
            )
        if indent < 0:
            raise ValueError("indent must be non-negative")
    data = report_to_dict(report)
    return json.dumps(
        data,
        ensure_ascii=False,
        indent=indent,
        sort_keys=False,
        allow_nan=False,
    )


def _reject_duplicate_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON object key: {key!r}")
        result[key] = value
    return result


def _reject_constant(value: str) -> object:
    raise ValueError(f"non-finite JSON number is not allowed: {value}")


def report_from_json(payload: str) -> RootCauseReport:
    """Parse and validate schema-v1 JSON text into a report.

    Duplicate JSON object keys, non-finite numbers, malformed JSON, wrong
    top-level JSON types, schema mismatches, and invalid report content are
    rejected with :class:`ReportSerializationError`.
    """
    if not isinstance(payload, str):
        raise TypeError(
            "payload must be a str, got "
            f"{type(payload).__name__}"
        )
    try:
        data = json.loads(
            payload,
            object_pairs_hook=_reject_duplicate_keys,
            parse_constant=_reject_constant,
        )
    except (ValueError, json.JSONDecodeError) as exc:
        raise ReportSerializationError(
            f"invalid JSON report payload: {exc}"
        ) from exc
    if not isinstance(data, dict):
        raise ReportSerializationError(
            "report JSON payload must decode to an object"
        )
    return report_from_dict(data)
