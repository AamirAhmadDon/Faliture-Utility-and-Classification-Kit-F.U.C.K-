"""Exception hierarchy for the integration and orchestration layer.

All integration-specific errors derive from :class:`IntegrationError`.
Configuration and invalid-result errors also inherit from :class:`ValueError`
so callers can catch either the domain-specific exception or the standard
category. Errors raised by underlying engines keep their original types and
hierarchies; the orchestration layer never replaces them with integration
exceptions.
"""

from __future__ import annotations

__all__ = [
    "IntegrationConfigurationError",
    "IntegrationError",
    "InvalidAnalysisResultError",
    "InvalidStageResultError",
]


class IntegrationError(Exception):
    """Base class for errors raised by FUCK's integration layer."""


class IntegrationConfigurationError(IntegrationError, ValueError):
    """Raised when a pipeline configuration is invalid."""


class InvalidStageResultError(IntegrationError, ValueError):
    """Raised when a stage result is malformed or internally inconsistent."""


class InvalidAnalysisResultError(IntegrationError, ValueError):
    """Raised when an integrated analysis result is malformed or inconsistent."""
