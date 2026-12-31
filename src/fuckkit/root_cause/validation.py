"""Internal validation helpers for root-cause models."""

from __future__ import annotations

from ..validation import DescriptionValidationError, validate_description
from .errors import InvalidEvidenceError

__all__: list[str] = []


def require_text(
    value: object,
    field_name: str,
    error_type: type[Exception],
) -> str:
    """Validate a non-empty string field and trim surrounding whitespace.

    Args:
        value: Candidate field value.
        field_name: Field name used in error messages.
        error_type: Domain exception raised when the trimmed text is empty.

    Returns:
        The stripped non-empty string.

    Raises:
        TypeError: If ``value`` is not a string.
        error_type: If ``value`` is empty or whitespace-only.
    """
    if not isinstance(value, str):
        raise TypeError(
            f"{field_name} must be a str, got {type(value).__name__}"
        )
    stripped = value.strip()
    if not stripped:
        raise error_type(f"{field_name} must not be empty")
    return stripped


def require_optional_text(
    value: object,
    field_name: str,
    error_type: type[Exception],
) -> str | None:
    """Validate an optional non-empty string field.

    ``None`` remains ``None``. Any other value is validated and trimmed with
    :func:`require_text`.
    """
    if value is None:
        return None
    return require_text(value, field_name, error_type)


def require_evidence_content(value: object) -> str:
    """Validate evidence content using the existing description rules.

    Evidence content is an observation about a failure, so it follows the same
    text constraints as :func:`fuckkit.validate_description`: it must be a
    non-empty string with at least one alphanumeric character, at most 10,000
    characters after trimming, and surrounding whitespace is removed while
    internal content is preserved.

    Args:
        value: Candidate evidence content value.

    Returns:
        The validated, trimmed evidence content.

    Raises:
        TypeError: If ``value`` is not a string.
        InvalidEvidenceError: If ``value`` fails description validation.
    """
    if not isinstance(value, str):
        raise TypeError(
            f"content must be a str, got {type(value).__name__}"
        )
    try:
        return validate_description(value)
    except DescriptionValidationError as exc:
        raise InvalidEvidenceError(
            f"invalid evidence content: {exc}"
        ) from exc
