"""Exception hierarchy for the root-cause foundation and reasoning engine.

All root-cause-specific errors derive from :class:`RootCauseError`. Errors for
invalid model values, reasoning inputs, or reasoning results also inherit from
:class:`ValueError` so callers can catch either the domain-specific exception
or the standard category.
"""

from __future__ import annotations

__all__ = [
    "DuplicateEvidenceReferenceError",
    "DuplicateHypothesisError",
    "InvalidEvidenceError",
    "InvalidHypothesisError",
    "InvalidReasoningInputError",
    "InvalidReasoningResultError",
    "RootCauseError",
    "RootCauseValidationError",
]


class RootCauseError(Exception):
    """Base class for errors raised by the root-cause foundation and engine."""


class RootCauseValidationError(RootCauseError, ValueError):
    """Base class for invalid root-cause models, inputs, and results."""


class InvalidEvidenceError(RootCauseValidationError):
    """Raised when evidence identity, type, content, or source is invalid."""


class InvalidHypothesisError(RootCauseValidationError):
    """Raised when a hypothesis field is invalid or its status is inconsistent."""


class DuplicateEvidenceReferenceError(InvalidHypothesisError):
    """Raised when a hypothesis references one evidence ID more than once."""


class InvalidReasoningInputError(RootCauseValidationError):
    """Base class for invalid inputs supplied to the reasoning engine."""


class DuplicateHypothesisError(InvalidReasoningInputError):
    """Raised when a reasoning input contains duplicate hypothesis IDs."""


class InvalidReasoningResultError(RootCauseValidationError):
    """Raised when a reasoning result is malformed or internally inconsistent."""
