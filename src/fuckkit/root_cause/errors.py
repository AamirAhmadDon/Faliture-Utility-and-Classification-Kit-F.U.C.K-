"""Exception hierarchy for root-cause models, reasoning, and reporting.

All root-cause-specific errors derive from :class:`RootCauseError`. Errors for
invalid model values, reasoning inputs, reasoning results, reports, or
serialized report data also inherit from :class:`ValueError` so callers can
catch either the domain-specific exception or the standard category.
"""

from __future__ import annotations

__all__ = [
    "DuplicateEvidenceReferenceError",
    "DuplicateHypothesisError",
    "InvalidEvidenceError",
    "InvalidHypothesisError",
    "InvalidReasoningInputError",
    "InvalidReasoningResultError",
    "InvalidReportError",
    "ReportSerializationError",
    "RootCauseError",
    "RootCauseValidationError",
]


class RootCauseError(Exception):
    """Base class for errors raised by root-cause models, reasoning, or reports."""


class RootCauseValidationError(RootCauseError, ValueError):
    """Base class for invalid root-cause models, inputs, results, and reports."""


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


class InvalidReportError(RootCauseValidationError):
    """Raised when a root-cause report is malformed or inconsistent."""


class ReportSerializationError(InvalidReportError):
    """Raised when serialized report data is malformed or inconsistent."""
