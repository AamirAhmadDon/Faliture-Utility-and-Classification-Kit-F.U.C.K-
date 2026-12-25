"""Deterministic rule-based classification foundation for FUCK™.

This module defines explicit, immutable classification rules and a
deterministic evaluator that matches them against a
:class:`fuckkit.preprocessing.PreprocessingResult`.

Matching is exact whole-term, case-insensitive membership over the
preprocessing result's tokens and keywords: every required term must be
present and no excluded term may be present. Rules are plain data; no
expression language, ``eval()``, or dynamic code execution is involved.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from itertools import chain

from .models import ClassificationResult, ClassificationStatus, RuleMatch
from .preprocessing import PreprocessingResult

__all__ = ["ClassificationRule", "RuleEngine"]


def _require_text(value: str, field_name: str) -> str:
    """Validate a non-empty string field and strip surrounding whitespace."""
    if not isinstance(value, str):
        raise TypeError(
            f"{field_name} must be a str, got {type(value).__name__}"
        )
    stripped = value.strip()
    if not stripped:
        raise ValueError(f"{field_name} must not be empty")
    return stripped


def _normalize_terms(
    terms: Iterable[str], field_name: str
) -> frozenset[str]:
    """Validate rule terms and return them as an immutable frozenset."""
    if isinstance(terms, str):
        raise TypeError(
            f"{field_name} must be an iterable of strings, not a single "
            "string"
        )
    try:
        iterator = iter(terms)
    except TypeError:
        raise TypeError(
            f"{field_name} must be an iterable of strings, got "
            f"{type(terms).__name__}"
        ) from None

    normalized: set[str] = set()
    seen_casefolded: set[str] = set()
    for term in iterator:
        if not isinstance(term, str):
            raise TypeError(
                f"{field_name} must contain only strings, got "
                f"{type(term).__name__}"
            )
        stripped = term.strip()
        if not stripped:
            raise ValueError(f"{field_name} must not contain empty terms")
        if any(character.isspace() for character in stripped):
            raise ValueError(
                f"{field_name} terms must not contain whitespace: "
                f"{stripped!r}"
            )
        if not any(character.isalnum() for character in stripped):
            raise ValueError(
                f"{field_name} terms must contain at least one "
                f"alphanumeric character: {stripped!r}"
            )
        key = stripped.casefold()
        if key in seen_casefolded:
            raise ValueError(
                f"{field_name} must not contain case-insensitive "
                f"duplicates: {stripped!r}"
            )
        seen_casefolded.add(key)
        normalized.add(stripped)
    return frozenset(normalized)


@dataclass(frozen=True, slots=True, init=False)
class ClassificationRule:
    """Immutable, explicit rule for deterministic failure classification.

    A rule matches a preprocessing result when every required term is present
    and no excluded term is present. Terms are compared using exact whole-term,
    case-insensitive equality against the result's tokens and keywords.

    Construction normalizes and validates the definition. Text fields and
    terms have surrounding whitespace stripped. Required and excluded terms
    must be non-empty strings without internal whitespace, must contain at
    least one alphanumeric character, and must not duplicate or overlap each
    other case-insensitively. Rules are plain data: no expressions are
    evaluated and no dynamic code is executed.

    Attributes:
        rule_id: Unique identifier of the rule.
        category: Failure category assigned when the rule matches.
        description: Human-readable description of what the rule detects.
        required_tokens: Non-empty frozenset of terms that must all be present.
        excluded_tokens: Frozenset of terms of which none may be present.
        priority: Evaluation precedence; higher values take precedence.
    """

    rule_id: str
    category: str
    description: str
    required_tokens: frozenset[str]
    excluded_tokens: frozenset[str]
    priority: int

    def __init__(
        self,
        rule_id: str,
        category: str,
        description: str,
        required_tokens: Iterable[str],
        excluded_tokens: Iterable[str] = (),
        priority: int = 0,
    ) -> None:
        rule_id_value = _require_text(rule_id, "rule_id")
        category_value = _require_text(category, "category")
        description_value = _require_text(description, "description")
        required = _normalize_terms(required_tokens, "required_tokens")
        excluded = _normalize_terms(excluded_tokens, "excluded_tokens")

        if not required:
            raise ValueError(
                "required_tokens must contain at least one term"
            )
        overlap = {term.casefold() for term in required} & {
            term.casefold() for term in excluded
        }
        if overlap:
            raise ValueError(
                "required_tokens and excluded_tokens must not overlap "
                f"(case-insensitively): {', '.join(sorted(overlap))}"
            )
        if not isinstance(priority, int) or isinstance(priority, bool):
            raise TypeError(
                f"priority must be an int, got {type(priority).__name__}"
            )

        object.__setattr__(self, "rule_id", rule_id_value)
        object.__setattr__(self, "category", category_value)
        object.__setattr__(self, "description", description_value)
        object.__setattr__(self, "required_tokens", required)
        object.__setattr__(self, "excluded_tokens", excluded)
        object.__setattr__(self, "priority", priority)


def _observed_tokens(result: PreprocessingResult) -> tuple[str, ...]:
    """Return unique token/keyword spellings in first-appearance order."""
    for field_name, terms in (
        ("tokens", result.tokens),
        ("keywords", result.keywords),
    ):
        if not isinstance(terms, tuple):
            raise TypeError(
                f"preprocessing_result.{field_name} must be a tuple of "
                f"strings, got {type(terms).__name__}"
            )
        for term in terms:
            if not isinstance(term, str):
                raise TypeError(
                    f"preprocessing_result.{field_name} must contain only "
                    f"strings, got {type(term).__name__}"
                )

    observed: list[str] = []
    seen: set[str] = set()
    for token in chain(result.tokens, result.keywords):
        key = token.casefold()
        if key not in seen:
            seen.add(key)
            observed.append(token)
    return tuple(observed)


def _match_rule(
    rule: ClassificationRule,
    observed: tuple[str, ...],
    observed_keys: set[str],
) -> RuleMatch | None:
    """Return match evidence when a rule matches the observed tokens."""
    required_keys = {term.casefold() for term in rule.required_tokens}
    if not required_keys <= observed_keys:
        return None
    if any(
        term.casefold() in observed_keys for term in rule.excluded_tokens
    ):
        return None
    matched_tokens = tuple(
        token
        for token in observed
        if token.casefold() in required_keys
    )
    return RuleMatch(
        rule_id=rule.rule_id,
        category=rule.category,
        description=rule.description,
        priority=rule.priority,
        matched_tokens=matched_tokens,
    )


@dataclass(frozen=True, slots=True, init=False)
class RuleEngine:
    """Immutable deterministic evaluator for a collection of rules.

    The engine has no global state: it holds its own immutable tuple of rules
    and evaluates them without modifying the rules or the preprocessing
    result. A rule matches when all of its required terms are present and none
    of its excluded terms are present. Terms are matched as whole tokens,
    case-insensitively, against the union of the result's ``tokens`` and
    ``keywords``.

    Matching rules are ordered by descending ``priority``; equal priorities
    are broken by ascending ``rule_id`` using standard string ordering. The
    first match is selected. Results are independent of the order in which
    rules were supplied to the engine.

    Attributes:
        rules: Immutable tuple of rules evaluated by this engine, in the order
            they were supplied.
    """

    rules: tuple[ClassificationRule, ...]

    def __init__(self, rules: Iterable[ClassificationRule] = ()) -> None:
        """Create an engine for the supplied rules.

        Args:
            rules: Iterable of :class:`ClassificationRule` instances. Rule
                identifiers must be unique (exact string equality). The
                iterable is consumed once and stored as an immutable tuple.

        Raises:
            TypeError: If ``rules`` is a single rule, is not iterable, or
                contains a non-rule value.
            ValueError: If two rules share the same ``rule_id``.
        """
        if isinstance(rules, ClassificationRule):
            raise TypeError(
                "rules must be an iterable of ClassificationRule, not a "
                "single rule"
            )
        try:
            iterator = iter(rules)
        except TypeError:
            raise TypeError(
                "rules must be an iterable of ClassificationRule, got "
                f"{type(rules).__name__}"
            ) from None

        validated: list[ClassificationRule] = []
        seen_ids: set[str] = set()
        for rule in iterator:
            if not isinstance(rule, ClassificationRule):
                raise TypeError(
                    "rules must contain only ClassificationRule instances, "
                    f"got {type(rule).__name__}"
                )
            if rule.rule_id in seen_ids:
                raise ValueError(f"duplicate rule_id: {rule.rule_id!r}")
            seen_ids.add(rule.rule_id)
            validated.append(rule)
        object.__setattr__(self, "rules", tuple(validated))

    def evaluate(
        self, preprocessing_result: PreprocessingResult
    ) -> ClassificationResult:
        """Evaluate all rules against a preprocessing result.

        Args:
            preprocessing_result: Valid preprocessing output to classify.

        Returns:
            An immutable :class:`fuckkit.models.ClassificationResult`. When no
            rule matches, its status is
            :attr:`fuckkit.models.ClassificationStatus.UNMATCHED`, its category
            and ``matched_rule_id`` are ``None``, and ``matches`` is empty.
            Otherwise ``matches`` contains every matching rule ordered by
            precedence (selected rule first). ``observed_tokens`` records the
            actual unique tokens and keywords considered, and
            ``selection_reason`` explains the deterministic precedence choice.
            Evidence is lexical only and does not establish a root cause.

        Raises:
            TypeError: If ``preprocessing_result`` is not a
                :class:`fuckkit.preprocessing.PreprocessingResult`, if its
                original description is not a string, or if its tokens or
                keywords are not tuples of strings.
        """
        if not isinstance(preprocessing_result, PreprocessingResult):
            raise TypeError(
                "preprocessing_result must be a PreprocessingResult, got "
                f"{type(preprocessing_result).__name__}"
            )
        if not isinstance(preprocessing_result.original_description, str):
            raise TypeError(
                "preprocessing_result.original_description must be a str, "
                "got "
                f"{type(preprocessing_result.original_description).__name__}"
            )

        observed = _observed_tokens(preprocessing_result)
        observed_keys = {token.casefold() for token in observed}
        matches: list[RuleMatch] = []
        for rule in self.rules:
            match = _match_rule(rule, observed, observed_keys)
            if match is not None:
                matches.append(match)

        matches.sort(key=lambda match: (-match.priority, match.rule_id))

        if not matches:
            return ClassificationResult(
                original_description=(
                    preprocessing_result.original_description
                ),
                status=ClassificationStatus.UNMATCHED,
                category=None,
                matched_rule_id=None,
                matches=(),
                observed_tokens=observed,
            )

        selected = matches[0]
        return ClassificationResult(
            original_description=preprocessing_result.original_description,
            status=ClassificationStatus.MATCHED,
            category=selected.category,
            matched_rule_id=selected.rule_id,
            matches=tuple(matches),
            observed_tokens=observed,
        )
