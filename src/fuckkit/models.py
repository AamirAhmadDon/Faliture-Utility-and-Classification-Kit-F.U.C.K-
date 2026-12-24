"""Structured data models for FUCK™."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

from .validation import validate_description

__all__ = [
    "ClassificationResult",
    "ClassificationStatus",
    "FailureRecord",
    "RuleMatch",
]


@dataclass(frozen=True, slots=True)
class FailureRecord:
    """Immutable structured representation of a failure description.

    A record keeps both the text exactly as supplied by the caller and the
    validated text that later processing stages will consume. The model is
    intentionally minimal for the current sprint and can be extended with
    future processing metadata.

    Attributes:
        original_description: The exact description supplied by the caller,
            including any leading or trailing whitespace.
        validated_description: The validated description returned by
            :func:`fuckkit.validation.validate_description`, with surrounding
            whitespace removed.
    """

    original_description: str
    validated_description: str

    @classmethod
    def from_description(cls, description: str) -> FailureRecord:
        """Create a record from a raw failure description.

        The original description is preserved verbatim, while the validated
        description is produced by
        :func:`fuckkit.validation.validate_description`.

        Args:
            description: Raw failure description to validate and store.

        Returns:
            A new :class:`FailureRecord` containing the original and validated
            descriptions.

        Raises:
            TypeError: If ``description`` is not a string.
            DescriptionValidationError: If ``description`` fails content
                validation.
        """
        return cls(
            original_description=description,
            validated_description=validate_description(description),
        )


class ClassificationStatus(StrEnum):
    """Whether any rule matched a failure description."""

    MATCHED = "matched"
    UNMATCHED = "unmatched"


@dataclass(frozen=True, slots=True)
class RuleMatch:
    """Immutable evidence that a specific classification rule matched.

    Attributes:
        rule_id: Identifier of the matching rule.
        category: Failure category assigned by the matching rule.
        description: Human-readable description of the matching rule.
        priority: Priority of the matching rule; higher values win.
        matched_tokens: Actual tokens or keywords from the preprocessing
            result that satisfied the rule's required terms, in order of
            first appearance.
    """

    rule_id: str
    category: str
    description: str
    priority: int
    matched_tokens: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class ClassificationResult:
    """Immutable result of evaluating classification rules.

    A result is either matched or explicitly unmatched. An unmatched result
    never carries a category, a matched rule identifier, or rule matches.

    Attributes:
        original_description: Original failure description from the
            preprocessing result, preserved verbatim.
        status: Whether at least one rule matched.
        category: Category of the selected (highest-precedence) matching rule,
            or ``None`` when unmatched.
        matched_rule_id: Identifier of the selected matching rule, or ``None``
            when unmatched.
        matches: All matching rules ordered by evaluation precedence (selected
            rule first), or an empty tuple when unmatched.
    """

    original_description: str
    status: ClassificationStatus
    category: str | None
    matched_rule_id: str | None
    matches: tuple[RuleMatch, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.original_description, str):
            raise TypeError(
                "original_description must be a str, got "
                f"{type(self.original_description).__name__}"
            )
        if not isinstance(self.status, ClassificationStatus):
            raise TypeError(
                "status must be a ClassificationStatus, got "
                f"{type(self.status).__name__}"
            )
        if not isinstance(self.matches, tuple) or not all(
            isinstance(match, RuleMatch) for match in self.matches
        ):
            raise TypeError("matches must be a tuple of RuleMatch instances")

        if self.status is ClassificationStatus.UNMATCHED:
            if (
                self.category is not None
                or self.matched_rule_id is not None
                or self.matches
            ):
                raise ValueError(
                    "an unmatched result must not have a category, "
                    "matched_rule_id, or matches"
                )
            return

        if not self.matches:
            raise ValueError(
                "a matched result must contain at least one match"
            )
        selected = self.matches[0]
        if self.category != selected.category:
            raise ValueError(
                "category must match the selected (first) RuleMatch"
            )
        if self.matched_rule_id != selected.rule_id:
            raise ValueError(
                "matched_rule_id must match the selected (first) RuleMatch"
            )

    @property
    def selected_match(self) -> RuleMatch | None:
        """The highest-precedence matching rule, or ``None`` if unmatched."""
        return self.matches[0] if self.matches else None

    @property
    def other_matches(self) -> tuple[RuleMatch, ...]:
        """All matching rules except the selected one, in precedence order."""
        return self.matches[1:]
