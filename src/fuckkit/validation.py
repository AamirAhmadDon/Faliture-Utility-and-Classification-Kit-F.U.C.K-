"""Input validation for FUCK™ failure descriptions.

This module contains the first functional component of FUCK™: validating raw
failure descriptions before they enter later processing stages.
"""

from __future__ import annotations

from typing import Final

__all__ = [
    "MAX_DESCRIPTION_LENGTH",
    "DescriptionTooLongError",
    "DescriptionValidationError",
    "EmptyDescriptionError",
    "NonAlphanumericDescriptionError",
    "validate_description",
]

MAX_DESCRIPTION_LENGTH: Final[int] = 10_000
"""Maximum number of characters allowed in a validated description."""


class DescriptionValidationError(ValueError):
    """Base class for failure descriptions that fail content validation."""


class EmptyDescriptionError(DescriptionValidationError):
    """Raised when a description is empty or consists only of whitespace."""


class DescriptionTooLongError(DescriptionValidationError):
    """Raised when a description exceeds :data:`MAX_DESCRIPTION_LENGTH`."""


class NonAlphanumericDescriptionError(DescriptionValidationError):
    """Raised when a description contains no alphanumeric characters."""


def validate_description(description: str) -> str:
    """Validate and trim a failure description.

    Leading and trailing whitespace is removed. All other content — including
    letter case, punctuation, internal whitespace, and line breaks — is
    preserved exactly.

    The maximum length is applied to the trimmed description. An input whose
    surrounding whitespace is trimmed to at most
    :data:`MAX_DESCRIPTION_LENGTH` characters is therefore accepted.

    Args:
        description: Raw failure description to validate. Must be a ``str``.

    Returns:
        The validated description with surrounding whitespace removed.

    Raises:
        TypeError: If ``description`` is not a string.
        EmptyDescriptionError: If ``description`` is empty or contains only
            whitespace.
        DescriptionTooLongError: If the trimmed description is longer than
            :data:`MAX_DESCRIPTION_LENGTH` characters.
        NonAlphanumericDescriptionError: If the trimmed description contains
            no alphanumeric characters. Unicode letters and digits count as
            alphanumeric.
    """
    if not isinstance(description, str):
        raise TypeError(
            f"description must be a str, got {type(description).__name__}"
        )

    validated = description.strip()

    if not validated:
        if description:
            raise EmptyDescriptionError(
                "description must not contain only whitespace"
            )
        raise EmptyDescriptionError("description must not be empty")

    if len(validated) > MAX_DESCRIPTION_LENGTH:
        raise DescriptionTooLongError(
            f"description must not exceed {MAX_DESCRIPTION_LENGTH:,} "
            f"characters after trimming (got {len(validated):,})"
        )

    if not any(character.isalnum() for character in validated):
        raise NonAlphanumericDescriptionError(
            "description must contain at least one alphanumeric character"
        )

    return validated
