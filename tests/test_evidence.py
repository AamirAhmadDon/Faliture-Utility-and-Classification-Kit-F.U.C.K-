"""Tests for FUCK™ classification evidence and ambiguity reporting."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import FrozenInstanceError

import pytest

import fuckkit
from fuckkit import (
    DEFAULT_RULES,
    ClassificationResult,
    ClassificationRule,
    ClassificationStatus,
    FailureCategory,
    FailureRecord,
    PreprocessingResult,
    RuleEngine,
    RuleMatch,
    preprocess,
)

MATCHED = ClassificationStatus.MATCHED
UNMATCHED = ClassificationStatus.UNMATCHED


def _rule(
    rule_id: str,
    *,
    category: str = "general",
    required_tokens: Iterable[str] = ("failure",),
    excluded_tokens: Iterable[str] = (),
    priority: int = 0,
) -> ClassificationRule:
    """Build an evidence test rule with concise defaults."""
    return ClassificationRule(
        rule_id=rule_id,
        category=category,
        description=f"Test rule {rule_id}.",
        required_tokens=required_tokens,
        excluded_tokens=excluded_tokens,
        priority=priority,
    )


def _match(
    rule_id: str,
    *,
    category: str = "general",
    priority: int = 0,
    matched_tokens: tuple[str, ...] = ("failure",),
) -> RuleMatch:
    """Build a RuleMatch with concise defaults."""
    return RuleMatch(
        rule_id=rule_id,
        category=category,
        description=f"Test rule {rule_id}.",
        priority=priority,
        matched_tokens=matched_tokens,
    )


# ---------------------------------------------------------------------------
# Public API and backward compatibility
# ---------------------------------------------------------------------------


def test_evidence_api_preserves_public_exports() -> None:
    assert fuckkit.ClassificationResult is ClassificationResult
    assert fuckkit.FailureCategory is FailureCategory
    assert fuckkit.DEFAULT_RULES is DEFAULT_RULES


def test_direct_construction_defaults_observed_tokens_to_empty_tuple() -> None:
    result = ClassificationResult(
        original_description="Disk failure",
        status=UNMATCHED,
        category=None,
        matched_rule_id=None,
        matches=(),
    )

    assert result.observed_tokens == ()
    assert result.selection_reason == "No rule matched."


def test_observed_tokens_preserves_existing_result_equality() -> None:
    raw = "  Database connection refused.\n"
    result = RuleEngine().evaluate(preprocess(raw))
    legacy_expected = ClassificationResult(
        original_description=raw,
        status=UNMATCHED,
        category=None,
        matched_rule_id=None,
        matches=(),
    )

    assert result.observed_tokens == ("Database", "connection", "refused")
    assert result == legacy_expected


def test_empty_engine_reports_observed_tokens_without_matches() -> None:
    result = RuleEngine().evaluate(preprocess("Disk failure"))

    assert result.status is UNMATCHED
    assert result.matches == ()
    assert result.observed_tokens == ("Disk", "failure")
    assert result.selection_reason == "No rule matched."


# ---------------------------------------------------------------------------
# Evidence accuracy and immutability
# ---------------------------------------------------------------------------


def test_matched_evidence_reports_actual_observed_spellings() -> None:
    engine = RuleEngine(
        [
            _rule(
                "connection-timeout",
                category="network",
                required_tokens=("connection", "timeout"),
                priority=4,
            )
        ]
    )

    result = engine.evaluate(
        preprocess("TIMEOUT before Connection then timeout")
    )

    assert result.status is MATCHED
    assert result.selected_match is not None
    assert result.selected_match.matched_tokens == (
        "TIMEOUT",
        "Connection",
    )
    assert result.observed_tokens == (
        "TIMEOUT",
        "before",
        "Connection",
        "then",
    )
    assert result.selected_match.matched_tokens != ("connection", "timeout")
    assert result.selection_reason == (
        "Selected 'connection-timeout': only matching rule."
    )


def test_evidence_uses_union_of_tokens_and_keywords() -> None:
    preprocessing = PreprocessingResult(
        original_description="Synthetic evidence input",
        validated_description="Synthetic evidence input",
        normalized_description="Synthetic evidence input",
        tokens=("Database",),
        keywords=("Database", "refused", "refused"),
    )
    engine = RuleEngine(
        [_rule("db-refused", required_tokens=("database", "refused"))]
    )

    result = engine.evaluate(preprocessing)

    assert result.observed_tokens == ("Database", "refused")
    assert result.selected_match is not None
    assert result.selected_match.matched_tokens == (
        "Database",
        "refused",
    )


def test_unmatched_synthetic_evidence_is_preserved_without_invention() -> None:
    preprocessing = PreprocessingResult(
        original_description="Synthetic unmatched input",
        validated_description="Synthetic unmatched input",
        normalized_description="Synthetic unmatched input",
        tokens=("Alpha",),
        keywords=("alpha", "Beta"),
    )

    result = RuleEngine(
        [_rule("disk", required_tokens=("disk",))]
    ).evaluate(preprocessing)

    assert result.status is UNMATCHED
    assert result.category is None
    assert result.matched_rule_id is None
    assert result.matches == ()
    assert result.selected_match is None
    assert result.other_matches == ()
    assert result.observed_tokens == ("Alpha", "Beta")
    assert result.selection_reason == "No rule matched."


def test_evidence_fields_and_properties_are_immutable() -> None:
    result = RuleEngine(DEFAULT_RULES).evaluate(
        preprocess("Database connection refused")
    )

    with pytest.raises(FrozenInstanceError):
        result.observed_tokens = ()  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        result.selection_reason = "changed"  # type: ignore[misc]

    assert result.observed_tokens == (
        "Database",
        "connection",
        "refused",
    )
    assert result.selection_reason.startswith(
        "Selected 'database-connection-refused'"
    )


@pytest.mark.parametrize(
    "observed_tokens",
    [
        pytest.param(["disk"], id="list"),
        pytest.param(("disk", 1), id="non-string-item"),
        pytest.param(None, id="none"),
    ],
)
def test_result_rejects_invalid_observed_tokens(
    observed_tokens: object,
) -> None:
    with pytest.raises(
        TypeError,
        match="observed_tokens must be a tuple of strings",
    ):
        ClassificationResult(
            original_description="Disk failure",
            status=UNMATCHED,
            category=None,
            matched_rule_id=None,
            matches=(),
            observed_tokens=observed_tokens,  # type: ignore[arg-type]
        )


def test_result_does_not_expose_confidence_or_root_cause() -> None:
    result = RuleEngine(DEFAULT_RULES).evaluate(
        preprocess("Database connection refused")
    )

    assert not hasattr(result, "confidence")
    assert not hasattr(result, "root_cause")
    assert result.selection_reason == (
        "Selected 'database-connection-refused': higher priority than 1 "
        "other matching rule (80 > 60)."
    )


# ---------------------------------------------------------------------------
# Multiple matches and precedence explanations
# ---------------------------------------------------------------------------


def test_default_ambiguity_reports_selected_and_other_matches() -> None:
    result = RuleEngine(DEFAULT_RULES).evaluate(
        preprocess("Database connection refused")
    )

    assert result.status is MATCHED
    assert result.category == FailureCategory.DATABASE_CONNECTIVITY.value
    assert result.matched_rule_id == "database-connection-refused"
    assert result.selected_match is not None
    assert result.selected_match.matched_tokens == (
        "Database",
        "connection",
        "refused",
    )
    assert [match.rule_id for match in result.other_matches] == [
        "network-connection-refused"
    ]
    assert [match.priority for match in result.matches] == [80, 60]
    assert result.observed_tokens == (
        "Database",
        "connection",
        "refused",
    )
    assert result.selection_reason == (
        "Selected 'database-connection-refused': higher priority than 1 "
        "other matching rule (80 > 60)."
    )


def test_related_rules_in_same_category_report_priority_explanation() -> None:
    result = RuleEngine(DEFAULT_RULES).evaluate(
        preprocess("Unhandled exception in worker")
    )

    assert result.category == FailureCategory.APPLICATION_RUNTIME.value
    assert result.matched_rule_id == "runtime-unhandled-exception"
    assert [match.rule_id for match in result.matches] == [
        "runtime-unhandled-exception",
        "runtime-exception",
    ]
    assert [match.priority for match in result.matches] == [60, 40]
    assert result.selected_match is not None
    assert result.selected_match.matched_tokens == (
        "Unhandled",
        "exception",
    )
    assert result.selection_reason == (
        "Selected 'runtime-unhandled-exception': higher priority than 1 "
        "other matching rule (60 > 40)."
    )


def test_priority_explanation_counts_all_other_matches() -> None:
    rules = [
        _rule("high", priority=10, required_tokens=("failure",)),
        _rule("mid", priority=5, required_tokens=("failure",)),
        _rule("low", priority=1, required_tokens=("failure",)),
    ]
    result = RuleEngine(rules).evaluate(preprocess("Failure reported"))

    assert [match.rule_id for match in result.matches] == [
        "high",
        "mid",
        "low",
    ]
    assert [match.rule_id for match in result.other_matches] == [
        "mid",
        "low",
    ]
    assert result.selection_reason == (
        "Selected 'high': higher priority than 2 other matching rules "
        "(10 > 5)."
    )


def test_equal_priority_default_tie_reports_lexical_rule_id_rule() -> None:
    result = RuleEngine(DEFAULT_RULES).evaluate(
        preprocess("Login authentication failed")
    )

    assert result.category == (
        FailureCategory.AUTHENTICATION_AUTHORIZATION.value
    )
    assert result.matched_rule_id == "auth-authentication-failed"
    assert [match.rule_id for match in result.matches] == [
        "auth-authentication-failed",
        "auth-login-failed",
    ]
    assert [match.priority for match in result.matches] == [60, 60]
    assert result.selected_match is not None
    assert result.selected_match.matched_tokens == (
        "authentication",
        "failed",
    )
    assert result.observed_tokens == ("Login", "authentication", "failed")
    assert result.selection_reason == (
        "Selected 'auth-authentication-failed': highest priority (60) "
        "tied with 1 other matching rule; smaller rule_id sorts first "
        "('auth-authentication-failed' < 'auth-login-failed')."
    )


def test_tie_explanation_counts_only_equal_priority_others() -> None:
    rules = [
        _rule("gamma", priority=5, required_tokens=("failure",)),
        _rule("beta", priority=10, required_tokens=("failure",)),
        _rule("alpha", priority=10, required_tokens=("failure",)),
    ]
    result = RuleEngine(rules).evaluate(preprocess("Failure reported"))

    assert [match.rule_id for match in result.matches] == [
        "alpha",
        "beta",
        "gamma",
    ]
    assert result.selection_reason == (
        "Selected 'alpha': highest priority (10) tied with 1 other "
        "matching rule; smaller rule_id sorts first ('alpha' < 'beta')."
    )


def test_tie_explanation_uses_standard_string_ordering() -> None:
    rules = [
        _rule("rule-2", required_tokens=("failure",), priority=0),
        _rule("rule-10", required_tokens=("failure",), priority=0),
        _rule("Rule-1", required_tokens=("failure",), priority=0),
    ]
    result = RuleEngine(rules).evaluate(preprocess("Failure reported"))

    assert [match.rule_id for match in result.matches] == [
        "Rule-1",
        "rule-10",
        "rule-2",
    ]
    assert result.selection_reason == (
        "Selected 'Rule-1': highest priority (0) tied with 2 other "
        "matching rules; smaller rule_id sorts first "
        "('Rule-1' < 'rule-10')."
    )


def test_selection_reason_is_independent_of_rule_supply_order() -> None:
    preprocessing = preprocess("Login authentication failed")
    forward = RuleEngine(DEFAULT_RULES).evaluate(preprocessing)
    reversed_result = RuleEngine(tuple(reversed(DEFAULT_RULES))).evaluate(
        preprocessing
    )

    assert forward == reversed_result
    assert forward.observed_tokens == reversed_result.observed_tokens
    assert forward.selection_reason == reversed_result.selection_reason


# ---------------------------------------------------------------------------
# Required-plus-excluded tokens and fallback evidence
# ---------------------------------------------------------------------------


def test_default_excluded_rule_is_absent_from_matched_evidence() -> None:
    result = RuleEngine(DEFAULT_RULES).evaluate(
        preprocess("Exception handled successfully")
    )

    assert result.status is UNMATCHED
    assert result.category is None
    assert result.matched_rule_id is None
    assert result.matches == ()
    assert result.selected_match is None
    assert result.other_matches == ()
    assert result.observed_tokens == (
        "Exception",
        "handled",
        "successfully",
    )
    assert result.selection_reason == "No rule matched."


def test_excluded_higher_rule_is_not_reported_as_other_match() -> None:
    rules = [
        _rule(
            "high-excluded",
            category="network",
            required_tokens=("timeout",),
            excluded_tokens=("success",),
            priority=10,
        ),
        _rule(
            "low-fallback",
            category="general",
            required_tokens=("timeout",),
            priority=1,
        ),
    ]
    result = RuleEngine(rules).evaluate(
        preprocess("Timeout but success reported")
    )

    assert result.status is MATCHED
    assert result.matched_rule_id == "low-fallback"
    assert result.category == "general"
    assert [match.rule_id for match in result.matches] == ["low-fallback"]
    assert result.other_matches == ()
    assert result.observed_tokens == ("Timeout", "but", "success", "reported")
    assert result.selection_reason == (
        "Selected 'low-fallback': only matching rule."
    )


def test_required_and_excluded_tokens_both_present_prevents_matching() -> None:
    rule = _rule(
        "timeout-rule",
        required_tokens=("timeout",),
        excluded_tokens=("success",),
    )

    result = RuleEngine([rule]).evaluate(
        preprocess("Timeout with success")
    )

    assert result.status is UNMATCHED
    assert result.matches == ()
    assert result.observed_tokens == ("Timeout", "with", "success")
    assert result.selection_reason == "No rule matched."


# ---------------------------------------------------------------------------
# Unmatched evidence and manual result precedence fallback
# ---------------------------------------------------------------------------


def test_default_unmatched_description_retains_only_actual_evidence() -> None:
    result = RuleEngine(DEFAULT_RULES).evaluate(
        preprocess("Host unreachable")
    )

    assert result.status is UNMATCHED
    assert result.category is None
    assert result.matched_rule_id is None
    assert result.matches == ()
    assert result.selected_match is None
    assert result.other_matches == ()
    assert result.observed_tokens == ("Host", "unreachable")
    assert result.selection_reason == "No rule matched."


def test_manual_out_of_order_result_does_not_claim_false_priority() -> None:
    selected = _match("selected", priority=1)
    other = _match("other", priority=5)
    result = ClassificationResult(
        original_description="Manual failure",
        status=MATCHED,
        category="general",
        matched_rule_id="selected",
        matches=(selected, other),
        observed_tokens=("failure",),
    )

    assert result.selection_reason == (
        "Selected 'selected': first entry in matches."
    )


# ---------------------------------------------------------------------------
# End-to-end: FailureRecord -> PreprocessingResult -> Default Rules -> Result
# ---------------------------------------------------------------------------


def test_end_to_end_default_classification_reports_evidence() -> None:
    raw = "  Database connection refused after 3 retries.\n"
    record = FailureRecord.from_description(raw)
    preprocessing = preprocess(record)
    result = RuleEngine(DEFAULT_RULES).evaluate(preprocessing)

    assert record.original_description == raw
    assert record.validated_description == (
        "Database connection refused after 3 retries."
    )
    assert result.original_description == raw
    assert result.status is MATCHED
    assert result.category == FailureCategory.DATABASE_CONNECTIVITY.value
    assert result.matched_rule_id == "database-connection-refused"
    assert result.selected_match is not None
    assert result.selected_match.matched_tokens == (
        "Database",
        "connection",
        "refused",
    )
    assert [match.rule_id for match in result.other_matches] == [
        "network-connection-refused"
    ]
    assert result.observed_tokens == (
        "Database",
        "connection",
        "refused",
        "after",
        "3",
        "retries",
    )
    assert result.selection_reason == (
        "Selected 'database-connection-refused': higher priority than 1 "
        "other matching rule (80 > 60)."
    )


def test_end_to_end_default_unmatched_reports_evidence() -> None:
    raw = "  Host unreachable after checks.\n"
    record = FailureRecord.from_description(raw)
    preprocessing = preprocess(record)
    result = RuleEngine(DEFAULT_RULES).evaluate(preprocessing)

    assert result.original_description == raw
    assert result.status is UNMATCHED
    assert result.category is None
    assert result.matched_rule_id is None
    assert result.matches == ()
    assert result.observed_tokens == (
        "Host",
        "unreachable",
        "after",
        "checks",
    )
    assert result.selection_reason == "No rule matched."
