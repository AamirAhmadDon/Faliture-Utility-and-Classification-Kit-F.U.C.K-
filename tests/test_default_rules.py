"""Tests for FUCK™ default failure classification rules."""

from __future__ import annotations

from enum import StrEnum

import pytest

import fuckkit
from fuckkit import (
    DEFAULT_RULES,
    ClassificationRule,
    ClassificationStatus,
    FailureCategory,
    RuleEngine,
    preprocess,
)
from fuckkit import default_rules as default_rules_module
from fuckkit.default_rules import (
    DEFAULT_RULES as ModuleDefaultRules,
    FailureCategory as ModuleFailureCategory,
)

MATCHED = ClassificationStatus.MATCHED
UNMATCHED = ClassificationStatus.UNMATCHED

REPRESENTATIVE_CASES = (
    pytest.param(
        "Connection refused",
        "network-connection-refused",
        "network_connectivity",
        id="network-connection-refused",
    ),
    pytest.param(
        "Connection reset by peer",
        "network-connection-reset",
        "network_connectivity",
        id="network-connection-reset",
    ),
    pytest.param(
        "Network is unreachable",
        "network-unreachable",
        "network_connectivity",
        id="network-unreachable",
    ),
    pytest.param(
        "Request timeout",
        "timeout-reported",
        "timeout",
        id="timeout-reported",
    ),
    pytest.param(
        "Operation timed out",
        "timeout-timed-out",
        "timeout",
        id="timeout-timed-out",
    ),
    pytest.param(
        "Deadline exceeded",
        "timeout-deadline-exceeded",
        "timeout",
        id="timeout-deadline-exceeded",
    ),
    pytest.param(
        "Authentication failed",
        "auth-authentication-failed",
        "authentication_authorization",
        id="auth-authentication-failed",
    ),
    pytest.param(
        "Login failed",
        "auth-login-failed",
        "authentication_authorization",
        id="auth-login-failed",
    ),
    pytest.param(
        "Invalid credentials",
        "auth-invalid-credentials",
        "authentication_authorization",
        id="auth-invalid-credentials",
    ),
    pytest.param(
        "Access denied",
        "auth-access-denied",
        "authentication_authorization",
        id="auth-access-denied",
    ),
    pytest.param(
        "Database connection refused",
        "database-connection-refused",
        "database_connectivity",
        id="database-connection-refused",
    ),
    pytest.param(
        "Database connection failed",
        "database-connection-failed",
        "database_connectivity",
        id="database-connection-failed",
    ),
    pytest.param(
        "Database server unreachable",
        "database-unreachable",
        "database_connectivity",
        id="database-unreachable",
    ),
    pytest.param(
        "Out of memory",
        "resource-out-of-memory",
        "resource_exhaustion",
        id="resource-out-of-memory",
    ),
    pytest.param(
        "OOM detected",
        "resource-oom",
        "resource_exhaustion",
        id="resource-oom",
    ),
    pytest.param(
        "Disk full",
        "resource-disk-full",
        "resource_exhaustion",
        id="resource-disk-full",
    ),
    pytest.param(
        "No space left on device",
        "resource-no-space",
        "resource_exhaustion",
        id="resource-no-space",
    ),
    pytest.param(
        "Unhandled exception in worker",
        "runtime-unhandled-exception",
        "application_runtime",
        id="runtime-unhandled-exception",
    ),
    pytest.param(
        "Exception in worker",
        "runtime-exception",
        "application_runtime",
        id="runtime-exception",
    ),
    pytest.param(
        "Traceback in log",
        "runtime-traceback",
        "application_runtime",
        id="runtime-traceback",
    ),
    pytest.param(
        "NullPointerException thrown",
        "runtime-null-pointer-exception",
        "application_runtime",
        id="runtime-null-pointer-exception",
    ),
    pytest.param(
        "Missing configuration value",
        "configuration-missing",
        "configuration",
        id="configuration-missing",
    ),
    pytest.param(
        "Invalid configuration value",
        "configuration-invalid",
        "configuration",
        id="configuration-invalid",
    ),
    pytest.param(
        "Configuration error",
        "configuration-error",
        "configuration",
        id="configuration-error",
    ),
    pytest.param(
        "Configuration validation failed",
        "configuration-validation-failed",
        "configuration",
        id="configuration-validation-failed",
    ),
    pytest.param(
        "Validation failed for input",
        "input-validation-failed",
        "input_data_validation",
        id="input-validation-failed",
    ),
    pytest.param(
        "Validation error on input",
        "input-validation-error",
        "input_data_validation",
        id="input-validation-error",
    ),
    pytest.param(
        "Invalid input payload",
        "input-invalid-input",
        "input_data_validation",
        id="input-invalid-input",
    ),
    pytest.param(
        "Missing field email",
        "input-missing-field",
        "input_data_validation",
        id="input-missing-field",
    ),
    pytest.param(
        "Field email is required",
        "input-field-required",
        "input_data_validation",
        id="input-field-required",
    ),
)

EXPECTED_CATEGORY_VALUES = frozenset(
    {
        "network_connectivity",
        "timeout",
        "authentication_authorization",
        "database_connectivity",
        "resource_exhaustion",
        "application_runtime",
        "configuration",
        "input_data_validation",
    }
)

UNMATCHED_DESCRIPTIONS = (
    pytest.param(
        "Disk usage report generated",
        id="no-rule-tokens",
    ),
    pytest.param(
        "Routine maintenance completed",
        id="maintenance",
    ),
    pytest.param(
        "Exception handled successfully",
        id="excluded-handled-exception",
    ),
    pytest.param(
        "Host unreachable",
        id="bounded-library-host-gap",
    ),
    pytest.param(
        "Request completed successfully",
        id="successful-request",
    ),
)


# ---------------------------------------------------------------------------
# Public API and taxonomy
# ---------------------------------------------------------------------------


def test_package_exports_default_rule_library_api() -> None:
    assert fuckkit.default_rules is default_rules_module
    assert fuckkit.DEFAULT_RULES is DEFAULT_RULES
    assert fuckkit.FailureCategory is FailureCategory
    assert DEFAULT_RULES is ModuleDefaultRules
    assert FailureCategory is ModuleFailureCategory


def test_failure_category_defines_bounded_vocabulary() -> None:
    assert issubclass(FailureCategory, StrEnum)
    assert {category.value for category in FailureCategory} == (
        EXPECTED_CATEGORY_VALUES
    )
    assert len(FailureCategory) == 8
    for category in FailureCategory:
        assert isinstance(category, str)
        assert category.value == category.name.lower()
        assert category.value == category


# ---------------------------------------------------------------------------
# Default rule collection structure
# ---------------------------------------------------------------------------


def test_default_rules_is_non_empty_immutable_rule_tuple() -> None:
    assert isinstance(DEFAULT_RULES, tuple)
    assert len(DEFAULT_RULES) == 30
    assert all(
        isinstance(rule, ClassificationRule) for rule in DEFAULT_RULES
    )
    with pytest.raises(AttributeError):
        DEFAULT_RULES.append(DEFAULT_RULES[0])  # type: ignore[attr-defined]
    assert hash(DEFAULT_RULES) != 0 or DEFAULT_RULES == ()


def test_default_rule_ids_are_unique_and_non_empty() -> None:
    rule_ids = [rule.rule_id for rule in DEFAULT_RULES]

    assert all(rule_id for rule_id in rule_ids)
    assert len(rule_ids) == len(set(rule_ids))


def test_default_rule_categories_belong_to_vocabulary_and_cover_it() -> None:
    valid_categories = {category.value for category in FailureCategory}
    rule_categories = {rule.category for rule in DEFAULT_RULES}

    assert rule_categories <= valid_categories
    assert rule_categories == valid_categories


def test_default_rule_priorities_follow_specificity_bands() -> None:
    expected_band_by_term_count = {
        1: 40,
        2: 60,
        3: 80,
    }

    for rule in DEFAULT_RULES:
        term_count = len(rule.required_tokens)
        assert rule.priority == expected_band_by_term_count[term_count]


def test_default_rules_have_descriptions_and_unique_definitions() -> None:
    definitions = [
        (rule.category, rule.required_tokens, rule.excluded_tokens)
        for rule in DEFAULT_RULES
    ]

    assert all(rule.description for rule in DEFAULT_RULES)
    assert len(definitions) == len(set(definitions))


def test_default_rules_use_exclusions_deliberately() -> None:
    rules_by_id = {rule.rule_id: rule for rule in DEFAULT_RULES}

    assert rules_by_id["runtime-exception"].excluded_tokens == frozenset(
        {"handled", "expected"}
    )
    for rule_id in (
        "input-field-required",
        "input-invalid-input",
        "input-missing-field",
        "input-validation-error",
        "input-validation-failed",
    ):
        assert rules_by_id[rule_id].excluded_tokens == frozenset(
            {"configuration", "config"}
        )


def test_engine_snapshots_default_rules_unchanged() -> None:
    engine = RuleEngine(DEFAULT_RULES)

    assert engine.rules == DEFAULT_RULES
    assert engine.rules is not DEFAULT_RULES


# ---------------------------------------------------------------------------
# Representative classification
# ---------------------------------------------------------------------------


def test_representative_cases_cover_every_default_rule() -> None:
    tested_rule_ids = {case.values[1] for case in REPRESENTATIVE_CASES}

    assert tested_rule_ids == {rule.rule_id for rule in DEFAULT_RULES}


@pytest.mark.parametrize(
    ("description", "expected_rule_id", "expected_category"),
    REPRESENTATIVE_CASES,
)
def test_representative_descriptions_classify_correctly(
    description: str,
    expected_rule_id: str,
    expected_category: str,
) -> None:
    engine = RuleEngine(DEFAULT_RULES)

    result = engine.evaluate(preprocess(description))

    assert result.status is MATCHED
    assert result.matched_rule_id == expected_rule_id
    assert result.category == expected_category
    assert result.selected_match is not None
    assert result.selected_match.rule_id == expected_rule_id


def test_default_classification_is_case_insensitive() -> None:
    engine = RuleEngine(DEFAULT_RULES)

    result = engine.evaluate(preprocess("DATABASE CONNECTION REFUSED"))

    assert result.status is MATCHED
    assert result.matched_rule_id == "database-connection-refused"
    assert result.category == "database_connectivity"
    assert result.selected_match is not None
    assert result.selected_match.matched_tokens == (
        "DATABASE",
        "CONNECTION",
        "REFUSED",
    )


def test_default_rules_are_independent_of_supplied_order() -> None:
    engine = RuleEngine(DEFAULT_RULES)
    reversed_engine = RuleEngine(tuple(reversed(DEFAULT_RULES)))

    for case in REPRESENTATIVE_CASES:
        description = case.values[0]
        preprocessing = preprocess(description)
        first = engine.evaluate(preprocessing)
        second = reversed_engine.evaluate(preprocessing)
        assert first == second


# ---------------------------------------------------------------------------
# Ambiguity, priority, and exclusions
# ---------------------------------------------------------------------------


def test_database_connection_refused_prefers_database_over_network() -> None:
    engine = RuleEngine(DEFAULT_RULES)

    result = engine.evaluate(preprocess("Database connection refused"))

    assert result.status is MATCHED
    assert result.category == "database_connectivity"
    assert result.matched_rule_id == "database-connection-refused"
    assert [match.rule_id for match in result.matches] == [
        "database-connection-refused",
        "network-connection-refused",
    ]
    assert [match.priority for match in result.matches] == [80, 60]
    assert result.selected_match is result.matches[0]
    assert [match.rule_id for match in result.other_matches] == [
        "network-connection-refused"
    ]


def test_connection_reset_prefers_network_over_generic_timeout() -> None:
    engine = RuleEngine(DEFAULT_RULES)

    result = engine.evaluate(preprocess("Connection reset with timeout"))

    assert result.category == "network_connectivity"
    assert result.matched_rule_id == "network-connection-reset"
    assert [match.rule_id for match in result.matches] == [
        "network-connection-reset",
        "timeout-reported",
    ]
    assert [match.priority for match in result.matches] == [60, 40]


def test_out_of_memory_prefers_resource_over_generic_exception() -> None:
    engine = RuleEngine(DEFAULT_RULES)

    result = engine.evaluate(preprocess("Out of memory exception"))

    assert result.category == "resource_exhaustion"
    assert result.matched_rule_id == "resource-out-of-memory"
    assert [match.rule_id for match in result.matches] == [
        "resource-out-of-memory",
        "runtime-exception",
    ]
    assert result.selected_match is not None
    assert result.selected_match.matched_tokens == (
        "Out",
        "of",
        "memory",
    )


def test_equal_priority_auth_matches_break_ties_by_rule_id() -> None:
    engine = RuleEngine(DEFAULT_RULES)

    result = engine.evaluate(preprocess("Login authentication failed"))

    assert result.status is MATCHED
    assert result.category == "authentication_authorization"
    assert result.matched_rule_id == "auth-authentication-failed"
    assert [match.rule_id for match in result.matches] == [
        "auth-authentication-failed",
        "auth-login-failed",
    ]
    assert [match.priority for match in result.matches] == [60, 60]


def test_equal_priority_input_matches_break_ties_by_rule_id() -> None:
    engine = RuleEngine(DEFAULT_RULES)

    result = engine.evaluate(preprocess("Validation error: missing field"))

    assert result.status is MATCHED
    assert result.category == "input_data_validation"
    assert result.matched_rule_id == "input-missing-field"
    assert [match.rule_id for match in result.matches] == [
        "input-missing-field",
        "input-validation-error",
    ]
    assert [match.priority for match in result.matches] == [60, 60]


def test_configuration_exclusions_prevent_input_validation_matches() -> None:
    engine = RuleEngine(DEFAULT_RULES)

    missing = engine.evaluate(preprocess("Missing configuration field"))
    assert missing.matched_rule_id == "configuration-missing"
    assert [match.rule_id for match in missing.matches] == [
        "configuration-missing"
    ]

    invalid = engine.evaluate(preprocess("Invalid configuration input"))
    assert invalid.matched_rule_id == "configuration-invalid"
    assert [match.rule_id for match in invalid.matches] == [
        "configuration-invalid"
    ]

    validation = engine.evaluate(
        preprocess("Configuration validation failed")
    )
    assert validation.matched_rule_id == "configuration-validation-failed"
    assert [match.rule_id for match in validation.matches] == [
        "configuration-validation-failed"
    ]

    required = engine.evaluate(
        preprocess("Configuration field required")
    )
    assert required.status is UNMATCHED
    assert required.matches == ()


def test_default_rule_exclusion_prevents_handled_exception_match() -> None:
    engine = RuleEngine(DEFAULT_RULES)

    result = engine.evaluate(preprocess("Exception handled successfully"))

    assert result.status is UNMATCHED
    assert result.category is None
    assert result.matched_rule_id is None
    assert result.matches == ()


# ---------------------------------------------------------------------------
# Unmatched behavior
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("description", UNMATCHED_DESCRIPTIONS)
def test_unmatched_descriptions_produce_explicit_unmatched_result(
    description: str,
) -> None:
    engine = RuleEngine(DEFAULT_RULES)

    result = engine.evaluate(preprocess(description))

    assert result.status is UNMATCHED
    assert result.category is None
    assert result.matched_rule_id is None
    assert result.matches == ()
    assert result.selected_match is None
    assert result.other_matches == ()
    assert result.original_description == description


# ---------------------------------------------------------------------------
# Custom rules
# ---------------------------------------------------------------------------


def test_custom_rule_continues_to_work_independently() -> None:
    custom = ClassificationRule(
        rule_id="custom-disk",
        category="custom_category",
        description="Custom demonstration rule.",
        required_tokens=("disk",),
        priority=10,
    )

    result = RuleEngine([custom]).evaluate(preprocess("Disk failure"))

    assert result.status is MATCHED
    assert result.category == "custom_category"
    assert result.matched_rule_id == "custom-disk"
    assert [match.rule_id for match in result.matches] == ["custom-disk"]


def test_custom_rule_can_override_default_rules_with_higher_priority() -> None:
    custom = ClassificationRule(
        rule_id="custom-network-refused",
        category="custom_network",
        description="Custom high-priority connection refusal rule.",
        required_tokens=("connection", "refused"),
        priority=100,
    )
    engine = RuleEngine((*DEFAULT_RULES, custom))

    result = engine.evaluate(preprocess("Database connection refused"))

    assert result.matched_rule_id == "custom-network-refused"
    assert result.category == "custom_network"
    assert [match.rule_id for match in result.matches] == [
        "custom-network-refused",
        "database-connection-refused",
        "network-connection-refused",
    ]


def test_custom_rule_extends_default_rules_for_unmatched_description() -> None:
    custom = ClassificationRule(
        rule_id="custom-host-unreachable",
        category=FailureCategory.NETWORK_CONNECTIVITY.value,
        description="Custom host unreachable demonstration rule.",
        required_tokens=("host", "unreachable"),
        priority=60,
    )
    engine = RuleEngine((*DEFAULT_RULES, custom))

    result = engine.evaluate(preprocess("Host unreachable"))

    assert result.status is MATCHED
    assert result.category == "network_connectivity"
    assert result.matched_rule_id == "custom-host-unreachable"


def test_custom_rule_cannot_duplicate_default_rule_id() -> None:
    duplicate = ClassificationRule(
        rule_id="network-connection-refused",
        category="custom_network",
        description="Duplicate identifier.",
        required_tokens=("network",),
    )

    with pytest.raises(
        ValueError,
        match="duplicate rule_id: 'network-connection-refused'",
    ):
        RuleEngine((*DEFAULT_RULES, duplicate))
