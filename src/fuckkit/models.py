"""Structured data models for FUCK™."""

from __future__ import annotations

from dataclasses import dataclass

from .validation import validate_description

__all__ = ["FailureRecord"]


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
