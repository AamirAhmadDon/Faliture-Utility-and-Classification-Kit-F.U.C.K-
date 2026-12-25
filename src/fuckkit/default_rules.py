"""Bounded default failure classification rules for FUCK™.

This module provides the initial built-in failure category vocabulary and a
small default rule collection built from immutable
:class:`fuckkit.rules.ClassificationRule` definitions. The bounded initial
taxonomy covers eight categories:

* ``network_connectivity``
* ``timeout``
* ``authentication_authorization``
* ``database_connectivity``
* ``resource_exhaustion``
* ``application_runtime``
* ``configuration``
* ``input_data_validation``

It is a practical, lexically deterministic starting point, not a
comprehensive failure classification system or a root-cause catalogue. Only
explicit required and excluded tokens are matched; there is no expression
language or dynamic execution.

Rule matching uses the existing exact whole-token, case-insensitive
semantics of :class:`fuckkit.rules.RuleEngine`. Priority bands encode rule
specificity consistently:

* ``40``: single-token lexical cues.
* ``60``: two-token cues.
* ``80``: three-or-more-token composite cues.

Equal priorities are resolved by ascending ``rule_id``. Lexical matches are
evidence of reported failure terms only; they do not establish a definitive
cause.
"""

from __future__ import annotations

from enum import StrEnum
from typing import Final

from .rules import ClassificationRule

__all__ = ["DEFAULT_RULES", "FailureCategory"]


class FailureCategory(StrEnum):
    """Bounded initial vocabulary of failure categories.

    Values are stable, lowercase snake_case identifiers suitable for
    inspection, serialization, and future extension. The vocabulary is
    deliberately small and does not represent every possible failure domain.
    """

    NETWORK_CONNECTIVITY = "network_connectivity"
    TIMEOUT = "timeout"
    AUTHENTICATION_AUTHORIZATION = "authentication_authorization"
    DATABASE_CONNECTIVITY = "database_connectivity"
    RESOURCE_EXHAUSTION = "resource_exhaustion"
    APPLICATION_RUNTIME = "application_runtime"
    CONFIGURATION = "configuration"
    INPUT_DATA_VALIDATION = "input_data_validation"


DEFAULT_RULES: Final[tuple[ClassificationRule, ...]] = (
    # Network connectivity
    ClassificationRule(
        rule_id="network-connection-refused",
        category=FailureCategory.NETWORK_CONNECTIVITY.value,
        description="A connection was refused.",
        required_tokens=("connection", "refused"),
        priority=60,
    ),
    ClassificationRule(
        rule_id="network-connection-reset",
        category=FailureCategory.NETWORK_CONNECTIVITY.value,
        description="A connection was reset.",
        required_tokens=("connection", "reset"),
        priority=60,
    ),
    ClassificationRule(
        rule_id="network-unreachable",
        category=FailureCategory.NETWORK_CONNECTIVITY.value,
        description="A network was reported as unreachable.",
        required_tokens=("network", "unreachable"),
        priority=60,
    ),
    # Timeout
    ClassificationRule(
        rule_id="timeout-deadline-exceeded",
        category=FailureCategory.TIMEOUT.value,
        description="A deadline was reported as exceeded.",
        required_tokens=("deadline", "exceeded"),
        priority=60,
    ),
    ClassificationRule(
        rule_id="timeout-reported",
        category=FailureCategory.TIMEOUT.value,
        description="A timeout was reported.",
        required_tokens=("timeout",),
        priority=40,
    ),
    ClassificationRule(
        rule_id="timeout-timed-out",
        category=FailureCategory.TIMEOUT.value,
        description="An operation was reported as timed out.",
        required_tokens=("timed", "out"),
        priority=60,
    ),
    # Authentication and authorization
    ClassificationRule(
        rule_id="auth-access-denied",
        category=FailureCategory.AUTHENTICATION_AUTHORIZATION.value,
        description="Access was denied.",
        required_tokens=("access", "denied"),
        priority=60,
    ),
    ClassificationRule(
        rule_id="auth-authentication-failed",
        category=FailureCategory.AUTHENTICATION_AUTHORIZATION.value,
        description="Authentication failed.",
        required_tokens=("authentication", "failed"),
        priority=60,
    ),
    ClassificationRule(
        rule_id="auth-invalid-credentials",
        category=FailureCategory.AUTHENTICATION_AUTHORIZATION.value,
        description="Invalid credentials were supplied.",
        required_tokens=("invalid", "credentials"),
        priority=60,
    ),
    ClassificationRule(
        rule_id="auth-login-failed",
        category=FailureCategory.AUTHENTICATION_AUTHORIZATION.value,
        description="A login attempt failed.",
        required_tokens=("login", "failed"),
        priority=60,
    ),
    # Database connectivity
    ClassificationRule(
        rule_id="database-connection-failed",
        category=FailureCategory.DATABASE_CONNECTIVITY.value,
        description="A database connection failed.",
        required_tokens=("database", "connection", "failed"),
        priority=80,
    ),
    ClassificationRule(
        rule_id="database-connection-refused",
        category=FailureCategory.DATABASE_CONNECTIVITY.value,
        description="A database connection was refused.",
        required_tokens=("database", "connection", "refused"),
        priority=80,
    ),
    ClassificationRule(
        rule_id="database-unreachable",
        category=FailureCategory.DATABASE_CONNECTIVITY.value,
        description="A database was reported as unreachable.",
        required_tokens=("database", "unreachable"),
        priority=60,
    ),
    # Resource exhaustion
    ClassificationRule(
        rule_id="resource-disk-full",
        category=FailureCategory.RESOURCE_EXHAUSTION.value,
        description="A disk was reported as full.",
        required_tokens=("disk", "full"),
        priority=60,
    ),
    ClassificationRule(
        rule_id="resource-no-space",
        category=FailureCategory.RESOURCE_EXHAUSTION.value,
        description="No storage space was reported as available.",
        required_tokens=("no", "space"),
        priority=60,
    ),
    ClassificationRule(
        rule_id="resource-oom",
        category=FailureCategory.RESOURCE_EXHAUSTION.value,
        description="An OOM (out-of-memory) condition was reported.",
        required_tokens=("oom",),
        priority=40,
    ),
    ClassificationRule(
        rule_id="resource-out-of-memory",
        category=FailureCategory.RESOURCE_EXHAUSTION.value,
        description="An out-of-memory condition was reported.",
        required_tokens=("out", "of", "memory"),
        priority=80,
    ),
    # Application and runtime exceptions
    ClassificationRule(
        rule_id="runtime-exception",
        category=FailureCategory.APPLICATION_RUNTIME.value,
        description=(
            "A reported exception without handled or expected tokens."
        ),
        required_tokens=("exception",),
        excluded_tokens=("handled", "expected"),
        priority=40,
    ),
    ClassificationRule(
        rule_id="runtime-null-pointer-exception",
        category=FailureCategory.APPLICATION_RUNTIME.value,
        description="A NullPointerException token was reported.",
        required_tokens=("nullpointerexception",),
        priority=40,
    ),
    ClassificationRule(
        rule_id="runtime-traceback",
        category=FailureCategory.APPLICATION_RUNTIME.value,
        description="A traceback was reported.",
        required_tokens=("traceback",),
        priority=40,
    ),
    ClassificationRule(
        rule_id="runtime-unhandled-exception",
        category=FailureCategory.APPLICATION_RUNTIME.value,
        description="An unhandled exception was reported.",
        required_tokens=("unhandled", "exception"),
        priority=60,
    ),
    # Configuration errors
    ClassificationRule(
        rule_id="configuration-error",
        category=FailureCategory.CONFIGURATION.value,
        description="A configuration error was reported.",
        required_tokens=("configuration", "error"),
        priority=60,
    ),
    ClassificationRule(
        rule_id="configuration-invalid",
        category=FailureCategory.CONFIGURATION.value,
        description="An invalid configuration item was reported.",
        required_tokens=("invalid", "configuration"),
        priority=60,
    ),
    ClassificationRule(
        rule_id="configuration-missing",
        category=FailureCategory.CONFIGURATION.value,
        description="A missing configuration item was reported.",
        required_tokens=("missing", "configuration"),
        priority=60,
    ),
    ClassificationRule(
        rule_id="configuration-validation-failed",
        category=FailureCategory.CONFIGURATION.value,
        description="Configuration validation failed.",
        required_tokens=("configuration", "validation", "failed"),
        priority=80,
    ),
    # Input and data validation errors
    ClassificationRule(
        rule_id="input-field-required",
        category=FailureCategory.INPUT_DATA_VALIDATION.value,
        description="An input field was reported as required.",
        required_tokens=("field", "required"),
        excluded_tokens=("configuration", "config"),
        priority=60,
    ),
    ClassificationRule(
        rule_id="input-invalid-input",
        category=FailureCategory.INPUT_DATA_VALIDATION.value,
        description="Invalid input was reported.",
        required_tokens=("invalid", "input"),
        excluded_tokens=("configuration", "config"),
        priority=60,
    ),
    ClassificationRule(
        rule_id="input-missing-field",
        category=FailureCategory.INPUT_DATA_VALIDATION.value,
        description="A missing input field was reported.",
        required_tokens=("missing", "field"),
        excluded_tokens=("configuration", "config"),
        priority=60,
    ),
    ClassificationRule(
        rule_id="input-validation-error",
        category=FailureCategory.INPUT_DATA_VALIDATION.value,
        description="An input or data validation error was reported.",
        required_tokens=("validation", "error"),
        excluded_tokens=("configuration", "config"),
        priority=60,
    ),
    ClassificationRule(
        rule_id="input-validation-failed",
        category=FailureCategory.INPUT_DATA_VALIDATION.value,
        description="Input or data validation failed.",
        required_tokens=("validation", "failed"),
        excluded_tokens=("configuration", "config"),
        priority=60,
    ),
)
"""Initial built-in classification rules.

Every rule is a validated immutable :class:`ClassificationRule` with a
unique identifier, a category from :class:`FailureCategory`, a readable
description, explicit required and optional excluded tokens, and a priority
from the documented specificity bands. The tuple and its members are
immutable, and rule order has no effect on classification outcomes.
"""
