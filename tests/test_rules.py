"""Tests for FUCK™ rule-based classification."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import FrozenInstanceError
from itertools import permutations

import pytest

import fuckkit
from fuckkit import (
    ClassificationResult,
    ClassificationRule,
    ClassificationStatus,
    FailureRecord,
    PreprocessingResult,
    RuleEngine,
    RuleMatch,
    preprocess,
)
from fuckkit import models as models_module
from fuckkit import rules as rules_module
from fuckkit.models import (
    ClassificationResult as ModelsClassificationResult,
    ClassificationStatus as ModelsClassificationStatus,
    RuleMatch as ModelsRuleMatch,
)
from fuckkit.rules import (
    ClassificationRule as RulesClassificationRule,
    RuleEngine as RulesRuleEngine,
)

MATCHED = ClassificationStatus.MATCHED
UNMATCHED = ClassificationStatus.UNMATCHED


def _rule(
    rule_id: str = "rule",
    *,
    category: str = "general",
    description: str = "Demonstration rule.",
    required_tokens: Iterable[str] = ("failure",),
    excluded_tokens: Iterable[str] = (),
    priority: int = 0,
) -> ClassificationRule:
    """Build a rule with concise defaults for tests."""
    return ClassificationRule(
        rule_id=rule_id,
        category=category,
        description=description,
        required_tokens=required_tokens,
        excluded_tokens=excluded_tokens,
        priority=priority,
    )


def _match(
    rule_id: str = "rule",
    *,
    category: str = "general",
    description: str = "Demonstration rule.",
    priority: int = 0,
    matched_tokens: tuple[str, ...] = ("failure",),
) -> RuleMatch:
    """Build a rule match with concise defaults for tests."""
    return RuleMatch(
        rule_id=rule_id,
        category=category,
        description=description,
        priority=priority,
        matched_tokens=matched_tokens,
    )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def test_package_exports_rule_engine_api() -> None:
    assert fuckkit.rules is rules_module
    assert fuckkit.models is models_module
    assert fuckkit.ClassificationRule is ClassificationRule
    assert fuckkit.RuleEngine is RuleEngine
    assert fuckkit.RuleMatch is RuleMatch
    assert fuckkit.ClassificationResult is ClassificationResult
    assert fuckkit.ClassificationStatus is ClassificationStatus
    assert ClassificationRule is RulesClassificationRule
    assert RuleEngine is RulesRuleEngine
    assert RuleMatch is ModelsRuleMatch
    assert ClassificationResult is ModelsClassificationResult
    assert ClassificationStatus is ModelsClassificationStatus


def test_classification_status_values() -> None:
    assert MATCHED == "matched"
    assert UNMATCHED == "unmatched"
    assert MATCHED.value == "matched"
    assert UNMATCHED.value == "unmatched"


# ---------------------------------------------------------------------------
# Rule construction and validation
# ---------------------------------------------------------------------------


def test_rule_normalizes_and_exposes_definition() -> None:
    rule = ClassificationRule(
        rule_id="  net-timeout  ",
        category="  Network  ",
        description="  Connection timeout detected.  ",
        required_tokens=[" Timeout ", "connection"],
        excluded_tokens=[" success "],
        priority=7,
    )

    assert rule.rule_id == "net-timeout"
    assert rule.category == "Network"
    assert rule.description == "Connection timeout detected."
    assert rule.required_tokens == frozenset({"Timeout", "connection"})
    assert rule.excluded_tokens == frozenset({"success"})
    assert isinstance(rule.required_tokens, frozenset)
    assert isinstance(rule.excluded_tokens, frozenset)
    assert rule.priority == 7


def test_rule_defaults_to_no_exclusions_and_zero_priority() -> None:
    rule = ClassificationRule(
        rule_id="disk-full",
        category="storage",
        description="Disk is full.",
        required_tokens={"disk", "full"},
    )

    assert rule.required_tokens == frozenset({"disk", "full"})
    assert rule.excluded_tokens == frozenset()
    assert rule.priority == 0


def test_rule_consumes_term_iterators() -> None:
    required = (term for term in ("alpha", "beta"))
    excluded = (term for term in ("gamma", "delta"))

    rule = _rule(
        required_tokens=required,
        excluded_tokens=excluded,
    )

    assert rule.required_tokens == frozenset({"alpha", "beta"})
    assert rule.excluded_tokens == frozenset({"gamma", "delta"})


def test_rules_with_same_definition_are_equal_and_hashable() -> None:
    first = _rule(
        "same",
        required_tokens=["alpha", "beta"],
        excluded_tokens=["gamma", "delta"],
        priority=3,
    )
    second = _rule(
        "same",
        required_tokens=("beta", "alpha"),
        excluded_tokens=("delta", "gamma"),
        priority=3,
    )

    assert first == second
    assert hash(first) == hash(second)


def test_rule_is_immutable() -> None:
    rule = _rule()

    with pytest.raises(FrozenInstanceError):
        rule.rule_id = "changed"  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        rule.priority = 99  # type: ignore[misc]
    with pytest.raises(AttributeError):
        rule.required_tokens.add("other")  # type: ignore[attr-defined]

    assert rule.rule_id == "rule"
    assert rule.priority == 0


@pytest.mark.parametrize(
    "field_name", ["rule_id", "category", "description"]
)
def test_rule_rejects_non_string_text_fields(field_name: str) -> None:
    arguments: dict[str, object] = {
        "rule_id": "rule-id",
        "category": "general",
        "description": "Demonstration rule.",
    }
    arguments[field_name] = 123

    with pytest.raises(
        TypeError,
        match=f"{field_name} must be a str, got int",
    ):
        ClassificationRule(
            **arguments,  # type: ignore[arg-type]
            required_tokens=["failure"],
        )


@pytest.mark.parametrize(
    "field_name", ["rule_id", "category", "description"]
)
@pytest.mark.parametrize("value", ["", "   \t\n"])
def test_rule_rejects_empty_text_fields(
    field_name: str, value: str
) -> None:
    arguments: dict[str, object] = {
        "rule_id": "rule-id",
        "category": "general",
        "description": "Demonstration rule.",
    }
    arguments[field_name] = value

    with pytest.raises(
        ValueError,
        match=f"{field_name} must not be empty",
    ):
        ClassificationRule(
            **arguments,  # type: ignore[arg-type]
            required_tokens=["failure"],
        )


@pytest.mark.parametrize(
    "field_name", ["required_tokens", "excluded_tokens"]
)
def test_rule_rejects_single_string_terms(field_name: str) -> None:
    with pytest.raises(
        TypeError,
        match=(
            f"{field_name} must be an iterable of strings, "
            "not a single string"
        ),
    ):
        _rule(**{field_name: "failure"})


@pytest.mark.parametrize(
    "field_name", ["required_tokens", "excluded_tokens"]
)
def test_rule_rejects_non_iterable_terms(field_name: str) -> None:
    with pytest.raises(
        TypeError,
        match=(
            f"{field_name} must be an iterable of strings, got int"
        ),
    ):
        _rule(**{field_name: 42})


@pytest.mark.parametrize(
    "field_name", ["required_tokens", "excluded_tokens"]
)
def test_rule_rejects_non_string_terms(field_name: str) -> None:
    with pytest.raises(
        TypeError,
        match=f"{field_name} must contain only strings, got int",
    ):
        _rule(**{field_name: [42]})


def test_rule_requires_at_least_one_required_token() -> None:
    with pytest.raises(
        ValueError,
        match="required_tokens must contain at least one term",
    ):
        _rule(required_tokens=())


@pytest.mark.parametrize(
    ("field_name", "terms"),
    [
        pytest.param("required_tokens", [""], id="required-empty"),
        pytest.param("required_tokens", [" \t"], id="required-whitespace"),
        pytest.param("excluded_tokens", [""], id="excluded-empty"),
        pytest.param("excluded_tokens", ["  "], id="excluded-whitespace"),
    ],
)
def test_rule_rejects_empty_terms(
    field_name: str, terms: list[str]
) -> None:
    with pytest.raises(
        ValueError,
        match=f"{field_name} must not contain empty terms",
    ):
        _rule(**{field_name: terms})


@pytest.mark.parametrize(
    ("field_name", "terms"),
    [
        pytest.param("required_tokens", ["disk failure"], id="space"),
        pytest.param("required_tokens", [" disk\tfailure "], id="tab"),
        pytest.param("excluded_tokens", ["no timeout"], id="excluded"),
    ],
)
def test_rule_rejects_terms_with_internal_whitespace(
    field_name: str, terms: list[str]
) -> None:
    with pytest.raises(
        ValueError,
        match=f"{field_name} terms must not contain whitespace",
    ):
        _rule(**{field_name: terms})


@pytest.mark.parametrize(
    ("field_name", "terms"),
    [
        pytest.param("required_tokens", ["---"], id="required"),
        pytest.param("excluded_tokens", ["!!!"], id="excluded"),
    ],
)
def test_rule_rejects_terms_without_alphanumerics(
    field_name: str, terms: list[str]
) -> None:
    with pytest.raises(
        ValueError,
        match=(
            f"{field_name} terms must contain at least one "
            "alphanumeric character"
        ),
    ):
        _rule(**{field_name: terms})


@pytest.mark.parametrize(
    ("field_name", "terms"),
    [
        pytest.param(
            "required_tokens",
            ["Timeout", "timeout"],
            id="required",
        ),
        pytest.param(
            "excluded_tokens",
            ["Error", "ERROR"],
            id="excluded",
        ),
    ],
)
def test_rule_rejects_case_insensitive_duplicate_terms(
    field_name: str, terms: list[str]
) -> None:
    with pytest.raises(
        ValueError,
        match=f"{field_name} must not contain case-insensitive duplicates",
    ):
        _rule(**{field_name: terms})


def test_rule_rejects_overlapping_required_and_excluded_terms() -> None:
    with pytest.raises(ValueError, match="must not overlap"):
        _rule(required_tokens=["Timeout"], excluded_tokens=["timeout"])


@pytest.mark.parametrize("priority", [True, False, 1.5, "10", None])
def test_rule_rejects_non_integer_priority(priority: object) -> None:
    with pytest.raises(TypeError, match="priority must be an int"):
        _rule(priority=priority)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Engine construction and validation
# ---------------------------------------------------------------------------


def test_empty_engine_by_default() -> None:
    engine = RuleEngine()

    assert engine.rules == ()
    assert isinstance(engine.rules, tuple)


def test_engine_accepts_iterable_and_snapshots_it() -> None:
    first = _rule("first", required_tokens=["disk"])
    second = _rule("second", required_tokens=["failure"])
    source = [first, second]

    engine = RuleEngine(source)
    source.append(_rule("third", required_tokens=["network"], priority=99))
    source.reverse()

    assert engine.rules == (first, second)
    assert isinstance(engine.rules, tuple)
    assert engine.evaluate(preprocess("disk failure")).matched_rule_id == (
        "first"
    )
    assert engine.evaluate(preprocess("network")).status is UNMATCHED


def test_engine_accepts_generator_of_rules() -> None:
    first = _rule("first", required_tokens=["disk"])
    second = _rule("second", required_tokens=["failure"])
    engine = RuleEngine(rule for rule in (first, second))

    assert engine.rules == (first, second)


def test_engine_is_immutable() -> None:
    engine = RuleEngine([_rule()])

    with pytest.raises(FrozenInstanceError):
        engine.rules = ()  # type: ignore[misc]

    assert isinstance(engine.rules, tuple)


def test_engine_rejects_single_rule() -> None:
    with pytest.raises(
        TypeError,
        match="rules must be an iterable of ClassificationRule, not a",
    ):
        RuleEngine(_rule())  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("rules", "type_name"),
    [
        pytest.param(42, "int", id="integer"),
        pytest.param(None, "NoneType", id="none"),
        pytest.param(3.14, "float", id="float"),
    ],
)
def test_engine_rejects_non_iterable_rules(
    rules: object, type_name: str
) -> None:
    with pytest.raises(
        TypeError,
        match=(
            "rules must be an iterable of ClassificationRule, got "
            f"{type_name}"
        ),
    ):
        RuleEngine(rules)  # type: ignore[arg-type]


def test_engine_rejects_non_rule_items() -> None:
    with pytest.raises(
        TypeError,
        match="must contain only ClassificationRule instances, got str",
    ):
        RuleEngine([_rule(), "not a rule"])  # type: ignore[list-item]


def test_engine_rejects_duplicate_rule_ids() -> None:
    first = _rule("duplicate", required_tokens=["disk"])
    second = _rule("duplicate", required_tokens=["network"])

    with pytest.raises(ValueError, match="duplicate rule_id: 'duplicate'"):
        RuleEngine([first, second])


def test_engine_rule_ids_are_unique_by_exact_string() -> None:
    upper = _rule("R-1", required_tokens=["disk"])
    lower = _rule("r-1", required_tokens=["network"])

    engine = RuleEngine([upper, lower])

    assert engine.rules == (upper, lower)


# ---------------------------------------------------------------------------
# Evaluation: matching semantics
# ---------------------------------------------------------------------------


def test_evaluate_returns_matched_classification_result() -> None:
    raw = "  Connection TIMEOUT while reading.\n"
    preprocessing = preprocess(raw)
    rule = ClassificationRule(
        rule_id="net-timeout",
        category="network",
        description="Connection timeout.",
        required_tokens=["timeout"],
        priority=10,
    )
    expected_match = RuleMatch(
        rule_id="net-timeout",
        category="network",
        description="Connection timeout.",
        priority=10,
        matched_tokens=("TIMEOUT",),
    )

    result = RuleEngine([rule]).evaluate(preprocessing)

    assert isinstance(result, ClassificationResult)
    assert result.original_description == raw
    assert result.status is MATCHED
    assert result.category == "network"
    assert result.matched_rule_id == "net-timeout"
    assert result.matches == (expected_match,)
    assert result.selected_match == expected_match
    assert result.other_matches == ()


@pytest.mark.parametrize(
    ("description", "expected_status"),
    [
        pytest.param("Connection timeout", MATCHED, id="both-present"),
        pytest.param(
            "Connection refused", UNMATCHED, id="missing-timeout"
        ),
        pytest.param("Timeout detected", UNMATCHED, id="missing-connection"),
        pytest.param("Disk failure", UNMATCHED, id="neither-present"),
    ],
)
def test_required_tokens_must_all_be_present(
    description: str, expected_status: ClassificationStatus
) -> None:
    engine = RuleEngine(
        [_rule(required_tokens=["connection", "timeout"])]
    )

    assert engine.evaluate(preprocess(description)).status is (
        expected_status
    )


@pytest.mark.parametrize(
    "word", ["timeout", "Timeout", "TIMEOUT", "TiMeOuT"]
)
def test_matching_is_case_insensitive(word: str) -> None:
    engine = RuleEngine([_rule(required_tokens=["timeout"])])

    result = engine.evaluate(preprocess(word))

    assert result.status is MATCHED
    assert result.selected_match is not None
    assert result.selected_match.matched_tokens == (word,)


def test_matching_is_case_insensitive_for_unicode_terms() -> None:
    engine = RuleEngine([_rule(required_tokens=["überhitzung"])])

    result = engine.evaluate(preprocess("Überhitzung erkannt"))

    assert result.status is MATCHED
    assert result.selected_match is not None
    assert result.selected_match.matched_tokens == ("Überhitzung",)


@pytest.mark.parametrize(
    ("rule_term", "description", "expected_status"),
    [
        pytest.param(
            "time",
            "timeout=5000ms",
            UNMATCHED,
            id="prefix-shorter-than-token",
        ),
        pytest.param(
            "timeout",
            "timeout=5000ms",
            UNMATCHED,
            id="prefix-of-connector-token",
        ),
        pytest.param(
            "timeout=5000ms",
            "timeout=5000ms",
            MATCHED,
            id="exact-connector-token",
        ),
        pytest.param(
            "timeout",
            "timeouts occurred",
            UNMATCHED,
            id="prefix-of-plural",
        ),
        pytest.param(
            "disk",
            "disk-0 failed",
            UNMATCHED,
            id="part-of-hyphenated-token",
        ),
        pytest.param(
            "disk-0",
            "disk-0 failed",
            MATCHED,
            id="hyphenated-token",
        ),
        pytest.param(
            "errors",
            "error occurred",
            UNMATCHED,
            id="plural-not-substring",
        ),
        pytest.param(
            "ERROR",
            "error occurred",
            MATCHED,
            id="case-insensitive-whole-token",
        ),
    ],
)
def test_matching_is_exact_whole_token(
    rule_term: str,
    description: str,
    expected_status: ClassificationStatus,
) -> None:
    engine = RuleEngine([_rule(required_tokens=[rule_term])])

    result = engine.evaluate(preprocess(description))

    assert result.status is expected_status


def test_excluded_tokens_prevent_matching() -> None:
    engine = RuleEngine(
        [
            _rule(
                required_tokens=["timeout"],
                excluded_tokens=["success"],
            )
        ]
    )

    assert engine.evaluate(preprocess("Timeout after retry")).status is (
        MATCHED
    )
    assert engine.evaluate(preprocess("Timeout but SUCCESS")).status is (
        UNMATCHED
    )
    assert engine.evaluate(preprocess("Timeout was successful")).status is (
        MATCHED
    )


def test_required_stopword_matches_via_preprocessed_tokens() -> None:
    preprocessing = preprocess("The disk failed")
    assert "The" in preprocessing.tokens
    assert "The" not in preprocessing.keywords

    result = RuleEngine([_rule(required_tokens=["the"])]).evaluate(
        preprocessing
    )

    assert result.status is MATCHED
    assert result.selected_match is not None
    assert result.selected_match.matched_tokens == ("The",)


def test_evaluate_scans_union_of_tokens_and_keywords() -> None:
    preprocessing = PreprocessingResult(
        original_description="synthetic failure",
        validated_description="synthetic failure",
        normalized_description="synthetic failure",
        tokens=("disk",),
        keywords=("disk", "extra_keyword"),
    )

    result = RuleEngine(
        [_rule(required_tokens=["extra_keyword"])]
    ).evaluate(preprocessing)

    assert result.status is MATCHED
    assert result.selected_match is not None
    assert result.selected_match.matched_tokens == ("extra_keyword",)


def test_matched_tokens_follow_first_appearance_order() -> None:
    engine = RuleEngine(
        [_rule(required_tokens=["second", "first", "third"])]
    )

    result = engine.evaluate(
        preprocess("First then SECOND finally third")
    )

    assert result.selected_match is not None
    assert result.selected_match.matched_tokens == (
        "First",
        "SECOND",
        "third",
    )


def test_matched_tokens_deduplicate_keeping_first_spelling() -> None:
    engine = RuleEngine([_rule(required_tokens=["timeout"])])

    result = engine.evaluate(preprocess("Timeout timeout TIMEOUT"))

    assert result.selected_match is not None
    assert result.selected_match.matched_tokens == ("Timeout",)


def test_matched_tokens_exclude_unrelated_tokens() -> None:
    engine = RuleEngine([_rule(required_tokens=["disk"])])

    result = engine.evaluate(preprocess("Disk failure at 10.0.0.1"))

    assert result.selected_match is not None
    assert result.selected_match.matched_tokens == ("Disk",)


# ---------------------------------------------------------------------------
# Evaluation: multiple matches and precedence
# ---------------------------------------------------------------------------


def test_all_matching_rules_returned_in_precedence_order() -> None:
    rules = [
        _rule(
            "low",
            category="general",
            required_tokens=["timeout"],
            priority=1,
        ),
        _rule(
            "high",
            category="network",
            required_tokens=["connection", "timeout"],
            priority=10,
        ),
        _rule(
            "mid",
            category="database",
            required_tokens=["database"],
            priority=5,
        ),
    ]

    result = RuleEngine(rules).evaluate(
        preprocess("Database connection timeout")
    )

    assert result.status is MATCHED
    assert result.category == "network"
    assert result.matched_rule_id == "high"
    assert [match.rule_id for match in result.matches] == [
        "high",
        "mid",
        "low",
    ]
    assert result.selected_match is result.matches[0]
    assert result.other_matches == result.matches[1:]


def test_equal_priorities_break_ties_by_rule_id_ascending() -> None:
    beta = _rule(
        "beta",
        category="category-beta",
        required_tokens=["timeout"],
        priority=5,
    )
    alpha = _rule(
        "alpha",
        category="category-alpha",
        required_tokens=["timeout"],
        priority=5,
    )
    preprocessing = preprocess("Connection timeout")

    result = RuleEngine([beta, alpha]).evaluate(preprocessing)
    reversed_result = RuleEngine([alpha, beta]).evaluate(preprocessing)

    assert result.matched_rule_id == "alpha"
    assert result.category == "category-alpha"
    assert [match.rule_id for match in result.matches] == [
        "alpha",
        "beta",
    ]
    assert result.selected_match is not None
    assert result.selected_match.rule_id == "alpha"
    assert [match.rule_id for match in result.other_matches] == ["beta"]
    assert reversed_result == result


def test_tie_breaking_uses_standard_string_ordering() -> None:
    rules = [
        _rule("rule-2", required_tokens=["failure"], priority=0),
        _rule("rule-10", required_tokens=["failure"], priority=0),
        _rule("Rule-1", required_tokens=["failure"], priority=0),
    ]

    result = RuleEngine(rules).evaluate(preprocess("failure"))

    assert [match.rule_id for match in result.matches] == [
        "Rule-1",
        "rule-10",
        "rule-2",
    ]


def test_rule_supply_order_does_not_change_result() -> None:
    rules = [
        _rule(
            "low",
            category="general",
            required_tokens=["timeout"],
            priority=1,
        ),
        _rule(
            "high",
            category="network",
            required_tokens=["connection", "timeout"],
            priority=10,
        ),
        _rule(
            "mid",
            category="database",
            required_tokens=["database"],
            priority=5,
        ),
    ]
    preprocessing = preprocess("Database connection timeout")
    expected = RuleEngine(rules).evaluate(preprocessing)

    for ordering in permutations(rules):
        assert RuleEngine(ordering).evaluate(preprocessing) == expected


def test_higher_priority_wins_for_negative_values() -> None:
    rules = [
        _rule("low", required_tokens=["failure"], priority=-10),
        _rule("high", required_tokens=["failure"], priority=-1),
    ]

    result = RuleEngine(rules).evaluate(preprocess("failure"))

    assert result.matched_rule_id == "high"
    assert [match.rule_id for match in result.matches] == ["high", "low"]


def test_excluded_token_skips_higher_priority_rule() -> None:
    excluded = _rule(
        "high-excluded",
        category="network",
        required_tokens=["timeout"],
        excluded_tokens=["success"],
        priority=10,
    )
    fallback = _rule(
        "low-fallback",
        category="general",
        required_tokens=["timeout"],
        priority=1,
    )
    engine = RuleEngine([excluded, fallback])

    matched = engine.evaluate(preprocess("Timeout after retry"))
    assert matched.matched_rule_id == "high-excluded"
    assert [match.rule_id for match in matched.matches] == [
        "high-excluded",
        "low-fallback",
    ]

    excluded_result = engine.evaluate(
        preprocess("Timeout with success")
    )
    assert excluded_result.matched_rule_id == "low-fallback"
    assert excluded_result.category == "general"
    assert [match.rule_id for match in excluded_result.matches] == [
        "low-fallback"
    ]


# ---------------------------------------------------------------------------
# Evaluation: empty and unmatched behavior
# ---------------------------------------------------------------------------


def test_empty_engine_returns_explicit_unmatched_result() -> None:
    raw = "  Database connection refused.\n"
    preprocessing = preprocess(raw)
    expected = ClassificationResult(
        original_description=raw,
        status=UNMATCHED,
        category=None,
        matched_rule_id=None,
        matches=(),
    )

    result = RuleEngine().evaluate(preprocessing)

    assert result == expected
    assert result.original_description == raw
    assert result.status is UNMATCHED
    assert result.category is None
    assert result.matched_rule_id is None
    assert result.matches == ()
    assert result.selected_match is None
    assert result.other_matches == ()


def test_non_matching_rules_return_unmatched_without_category() -> None:
    engine = RuleEngine(
        [
            _rule(
                "timeout",
                category="network",
                required_tokens=["timeout"],
            ),
            _rule(
                "disk",
                category="storage",
                required_tokens=["disk"],
            ),
        ]
    )

    result = engine.evaluate(preprocess("Database connection refused"))

    assert result.status is UNMATCHED
    assert result.category is None
    assert result.matched_rule_id is None
    assert result.matches == ()


# ---------------------------------------------------------------------------
# Determinism and immutability
# ---------------------------------------------------------------------------


def test_evaluation_is_deterministic_and_does_not_mutate_inputs() -> None:
    raw = "  Connection timeout while reading.\n"
    preprocessing = preprocess(raw)
    rule = _rule(
        "net-timeout",
        category="network",
        required_tokens=["connection", "timeout"],
        priority=3,
    )
    engine = RuleEngine([rule])
    preprocessing_before = (
        preprocessing.original_description,
        preprocessing.validated_description,
        preprocessing.normalized_description,
        preprocessing.tokens,
        preprocessing.keywords,
    )
    rules_before = engine.rules
    rule_before = (
        rule.rule_id,
        rule.category,
        rule.description,
        rule.required_tokens,
        rule.excluded_tokens,
        rule.priority,
    )

    first = engine.evaluate(preprocessing)
    second = engine.evaluate(preprocessing)

    assert first == second
    assert (
        preprocessing.original_description,
        preprocessing.validated_description,
        preprocessing.normalized_description,
        preprocessing.tokens,
        preprocessing.keywords,
    ) == preprocessing_before
    assert engine.rules == rules_before
    assert (
        rule.rule_id,
        rule.category,
        rule.description,
        rule.required_tokens,
        rule.excluded_tokens,
        rule.priority,
    ) == rule_before


# ---------------------------------------------------------------------------
# Classification result models
# ---------------------------------------------------------------------------


def test_rule_match_is_immutable() -> None:
    match = RuleMatch(
        rule_id="disk",
        category="storage",
        description="Disk failure.",
        priority=2,
        matched_tokens=("Disk", "failure"),
    )

    with pytest.raises(FrozenInstanceError):
        match.rule_id = "changed"  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        match.matched_tokens = ()  # type: ignore[misc]

    assert match.rule_id == "disk"
    assert match.matched_tokens == ("Disk", "failure")


def test_classification_result_is_immutable() -> None:
    result = RuleEngine(
        [_rule("disk", category="storage", required_tokens=["disk"])]
    ).evaluate(preprocess("disk failure"))

    with pytest.raises(FrozenInstanceError):
        result.category = "changed"  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        result.matches = ()  # type: ignore[misc]

    assert result.category == "storage"
    assert isinstance(result.matches, tuple)


def test_matched_result_exposes_selected_and_other_matches() -> None:
    selected = _match(
        "first",
        category="storage",
        matched_tokens=("Disk",),
    )
    other = _match(
        "second",
        category="general",
        matched_tokens=("failure",),
    )

    result = ClassificationResult(
        original_description="Disk failure",
        status=MATCHED,
        category="storage",
        matched_rule_id="first",
        matches=(selected, other),
    )

    assert result.selected_match == selected
    assert result.other_matches == (other,)


def test_classification_result_rejects_non_string_description() -> None:
    selected = _match("selected")

    with pytest.raises(
        TypeError,
        match="original_description must be a str, got int",
    ):
        ClassificationResult(
            original_description=123,  # type: ignore[arg-type]
            status=MATCHED,
            category=selected.category,
            matched_rule_id=selected.rule_id,
            matches=(selected,),
        )


def test_classification_result_rejects_non_status_value() -> None:
    with pytest.raises(
        TypeError,
        match="status must be a ClassificationStatus, got str",
    ):
        ClassificationResult(
            original_description="Disk failure",
            status="matched",  # type: ignore[arg-type]
            category=None,
            matched_rule_id=None,
            matches=(),
        )


@pytest.mark.parametrize(
    "matches",
    [
        pytest.param([], id="list"),
        pytest.param(None, id="none"),
        pytest.param(("not a match",), id="wrong-item"),
    ],
)
def test_classification_result_rejects_invalid_matches_tuple(
    matches: object,
) -> None:
    with pytest.raises(
        TypeError,
        match="matches must be a tuple of RuleMatch instances",
    ):
        ClassificationResult(
            original_description="Disk failure",
            status=UNMATCHED,
            category=None,
            matched_rule_id=None,
            matches=matches,  # type: ignore[arg-type]
        )


@pytest.mark.parametrize(
    ("category", "matched_rule_id", "matches"),
    [
        pytest.param("storage", None, (), id="category"),
        pytest.param(None, "rule", (), id="matched-rule-id"),
        pytest.param(None, None, (_match(),), id="matches"),
    ],
)
def test_unmatched_result_rejects_selected_fields(
    category: str | None,
    matched_rule_id: str | None,
    matches: tuple[RuleMatch, ...],
) -> None:
    with pytest.raises(
        ValueError,
        match="an unmatched result must not have",
    ):
        ClassificationResult(
            original_description="Disk failure",
            status=UNMATCHED,
            category=category,
            matched_rule_id=matched_rule_id,
            matches=matches,
        )


def test_matched_result_requires_at_least_one_match() -> None:
    with pytest.raises(
        ValueError,
        match="a matched result must contain at least one match",
    ):
        ClassificationResult(
            original_description="Disk failure",
            status=MATCHED,
            category="storage",
            matched_rule_id="selected",
            matches=(),
        )


def test_matched_result_category_must_match_selected_match() -> None:
    selected = _match("selected", category="storage")

    with pytest.raises(
        ValueError,
        match="category must match the selected",
    ):
        ClassificationResult(
            original_description="Disk failure",
            status=MATCHED,
            category="general",
            matched_rule_id="selected",
            matches=(selected,),
        )


def test_matched_result_rule_id_must_match_selected_match() -> None:
    selected = _match("selected", category="storage")

    with pytest.raises(
        ValueError,
        match="matched_rule_id must match the selected",
    ):
        ClassificationResult(
            original_description="Disk failure",
            status=MATCHED,
            category="storage",
            matched_rule_id="other",
            matches=(selected,),
        )


# ---------------------------------------------------------------------------
# Integration: FailureRecord -> PreprocessingResult -> RuleEngine -> Result
# ---------------------------------------------------------------------------


def test_full_pipeline_from_failure_record_to_classification() -> None:
    raw = "  Database connection refused after 3 retries.\n"
    record = FailureRecord.from_description(raw)
    preprocessing = preprocess(record)
    engine = RuleEngine(
        [
            ClassificationRule(
                rule_id="demo-db-refused",
                category="database",
                description=(
                    "Demonstration: database connection refused."
                ),
                required_tokens=("database", "connection", "refused"),
                excluded_tokens=("timeout",),
                priority=5,
            ),
            ClassificationRule(
                rule_id="demo-timeout",
                category="network",
                description="Demonstration: timeout reported.",
                required_tokens=("timeout",),
                priority=3,
            ),
        ]
    )

    classification = engine.evaluate(preprocessing)

    assert isinstance(classification, ClassificationResult)
    assert classification.original_description == raw
    assert classification.status is MATCHED
    assert classification.category == "database"
    assert classification.matched_rule_id == "demo-db-refused"
    assert classification.selected_match is not None
    assert classification.selected_match.matched_tokens == (
        "Database",
        "connection",
        "refused",
    )
    assert classification.other_matches == ()
    assert record.original_description == raw
    assert record.validated_description == (
        "Database connection refused after 3 retries."
    )
    assert preprocessing.tokens == (
        "Database",
        "connection",
        "refused",
        "after",
        "3",
        "retries",
    )


def test_full_pipeline_unmatched_preserves_original_description() -> None:
    raw = "  Disk usage at 95% on /dev/sda.\n"
    record = FailureRecord.from_description(raw)
    preprocessing = preprocess(record)
    engine = RuleEngine(
        [
            _rule(
                "demo-db-refused",
                category="database",
                required_tokens=["database", "refused"],
            ),
            _rule(
                "demo-timeout",
                category="network",
                required_tokens=["timeout"],
            ),
        ]
    )

    classification = engine.evaluate(preprocessing)

    assert classification.status is UNMATCHED
    assert classification.category is None
    assert classification.matched_rule_id is None
    assert classification.matches == ()
    assert classification.original_description == raw


def test_full_pipeline_selects_highest_priority_match() -> None:
    raw = "  Database connection timeout on 10.0.0.1.\n"
    record = FailureRecord.from_description(raw)
    preprocessing = preprocess(record)
    engine = RuleEngine(
        [
            _rule(
                "demo-generic-connection",
                category="general",
                required_tokens=["connection"],
                priority=4,
            ),
            _rule(
                "demo-network-timeout",
                category="network",
                required_tokens=["timeout"],
                priority=2,
            ),
            _rule(
                "demo-db-connection",
                category="database",
                required_tokens=["database", "connection"],
                priority=7,
            ),
        ]
    )

    classification = engine.evaluate(preprocessing)

    assert classification.status is MATCHED
    assert classification.category == "database"
    assert classification.matched_rule_id == "demo-db-connection"
    assert [match.rule_id for match in classification.matches] == [
        "demo-db-connection",
        "demo-generic-connection",
        "demo-network-timeout",
    ]
    assert classification.original_description == raw
    assert preprocessing.original_description == raw
    assert record.original_description == raw
