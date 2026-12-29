"""Exception hierarchy for the optional machine-learning engine.

All ML-specific errors derive from :class:`MLError`. Validation failures that
accept bad values also inherit from :class:`ValueError` or :class:`OSError`
where appropriate, so callers can catch either the specific ML error or the
standard category. Missing optional dependencies raise
:class:`MLDependencyError`, which is also an :class:`ImportError`.
"""

from __future__ import annotations

__all__ = [
    "ConflictingTrainingLabelsError",
    "EmptyTrainingDataError",
    "InsufficientEvaluationDataError",
    "InsufficientTrainingDataError",
    "InvalidLabelError",
    "InvalidTrainingExampleError",
    "MLError",
    "MLDependencyError",
    "ModelConfigurationError",
    "ModelLoadError",
    "ModelNotTrainedError",
    "ModelPersistenceError",
    "ModelSaveError",
    "PredictionError",
    "TrainingDataError",
]


class MLError(Exception):
    """Base class for errors raised by FUCK's ML engine."""


class MLDependencyError(MLError, ImportError):
    """Raised when optional machine-learning dependencies are unavailable."""


class TrainingDataError(MLError, ValueError):
    """Base class for invalid training examples or datasets."""


class EmptyTrainingDataError(TrainingDataError):
    """Raised when no usable training examples are supplied."""


class InvalidTrainingExampleError(TrainingDataError):
    """Raised when a training record has an invalid description."""


class InvalidLabelError(TrainingDataError):
    """Raised when a training label is missing, malformed, or unsupported."""


class ConflictingTrainingLabelsError(TrainingDataError):
    """Raised when one description is supplied with contradictory labels."""


class InsufficientTrainingDataError(TrainingDataError):
    """Raised when classes are too few or too sparsely represented to train."""


class InsufficientEvaluationDataError(InsufficientTrainingDataError):
    """Raised when a dataset is too small for a valid stratified evaluation."""


class ModelConfigurationError(MLError, ValueError):
    """Raised when model, split, or seed configuration is unsupported."""


class ModelNotTrainedError(MLError, RuntimeError):
    """Raised when prediction, saving, or inspection needs a trained model."""


class PredictionError(MLError, RuntimeError):
    """Raised when a trained model cannot produce a consistent prediction."""


class ModelPersistenceError(MLError, OSError):
    """Base class for model save/load failures."""


class ModelSaveError(ModelPersistenceError):
    """Raised when a model artifact cannot be saved safely."""


class ModelLoadError(ModelPersistenceError):
    """Raised when a model artifact is missing, incompatible, or malformed."""
