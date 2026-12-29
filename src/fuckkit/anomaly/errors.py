"""Exception hierarchy for the unsupervised anomaly detection engine.

All anomaly-specific errors derive from :class:`AnomalyError`. Errors for bad
values also inherit from :class:`ValueError` or :class:`OSError` where
appropriate, and missing optional dependencies raise
:class:`AnomalyDependencyError`, which is also an :class:`ImportError`.
"""

from __future__ import annotations

__all__ = [
    "AnomalyConfigurationError",
    "AnomalyDependencyError",
    "AnomalyError",
    "AnomalyEvaluationDataError",
    "AnomalyFeatureError",
    "AnomalyFitError",
    "AnomalyLoadError",
    "AnomalyModelNotTrainedError",
    "AnomalyPersistenceError",
    "AnomalyPredictionError",
    "AnomalySaveError",
    "EmptyAnomalyEvaluationDataError",
    "EmptyReferenceDataError",
    "InsufficientAnomalyEvaluationDataError",
    "InsufficientReferenceDataError",
    "InvalidAnomalyEvaluationExampleError",
    "InvalidReferenceDescriptionError",
    "ReferenceDataError",
]


class AnomalyError(Exception):
    """Base class for errors raised by FUCK's anomaly detection engine."""


class AnomalyDependencyError(AnomalyError, ImportError):
    """Raised when optional anomaly detection dependencies are unavailable."""


class AnomalyConfigurationError(AnomalyError, ValueError):
    """Raised when anomaly model configuration is invalid or incompatible."""


class ReferenceDataError(AnomalyError, ValueError):
    """Base class for invalid reference-data collections."""


class EmptyReferenceDataError(ReferenceDataError):
    """Raised when no reference descriptions are supplied."""


class InvalidReferenceDescriptionError(ReferenceDataError):
    """Raised when a reference entry is unsupported or fails validation."""


class InsufficientReferenceDataError(ReferenceDataError):
    """Raised when too few exact-unique or token-distinct references remain."""


class AnomalyFeatureError(AnomalyError, ValueError):
    """Raised when text yields no usable features or transformation fails."""


class AnomalyFitError(AnomalyError, RuntimeError):
    """Raised when the anomaly model cannot be fitted or calibrated."""


class AnomalyModelNotTrainedError(AnomalyError, RuntimeError):
    """Raised when prediction, evaluation, or saving needs a trained model."""


class AnomalyPredictionError(AnomalyError, RuntimeError):
    """Raised when a trained anomaly model returns inconsistent output."""


class AnomalyPersistenceError(AnomalyError, OSError):
    """Base class for anomaly model save/load failures."""


class AnomalySaveError(AnomalyPersistenceError):
    """Raised when an anomaly model artifact cannot be saved safely."""


class AnomalyLoadError(AnomalyPersistenceError):
    """Raised when an anomaly artifact is missing, incompatible, or invalid."""


class AnomalyEvaluationDataError(AnomalyError, ValueError):
    """Base class for invalid labelled anomaly evaluation data."""


class EmptyAnomalyEvaluationDataError(AnomalyEvaluationDataError):
    """Raised when no labelled evaluation examples are supplied."""


class InvalidAnomalyEvaluationExampleError(AnomalyEvaluationDataError):
    """Raised when an evaluation example is malformed or unsupported."""


class InsufficientAnomalyEvaluationDataError(AnomalyEvaluationDataError):
    """Raised when labelled examples cannot support anomaly metrics."""
