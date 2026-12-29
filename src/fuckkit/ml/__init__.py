"""Optional supervised machine-learning engine for FUCK™.

The ML package is independent of the deterministic rule engine. It validates
labelled descriptions against the built-in failure taxonomy, extracts
features through existing preprocessing, trains a scikit-learn TF-IDF +
logistic-regression pipeline, evaluates on a held-out split, predicts unseen
descriptions, and persists artifacts only to explicit caller-supplied paths.

Importing this package does not import scikit-learn; the optional dependency
is loaded only when training, splitting, evaluation, or artifact loading is
performed. Install it with ``python -m pip install -e ".[ml]"``.
"""

from __future__ import annotations

from .config import DEFAULT_RANDOM_STATE, MLModelConfig
from .data import (
    MIN_DISTINCT_LABELS,
    MIN_EXAMPLES_PER_CLASS,
    SUPPORTED_LABELS,
    TrainingDataset,
    TrainingExample,
    prepare_training_data,
)
from .engine import MLClassifier
from .errors import (
    ConflictingTrainingLabelsError,
    EmptyTrainingDataError,
    InsufficientEvaluationDataError,
    InsufficientTrainingDataError,
    InvalidLabelError,
    InvalidTrainingExampleError,
    MLError,
    MLDependencyError,
    ModelConfigurationError,
    ModelLoadError,
    ModelNotTrainedError,
    ModelPersistenceError,
    ModelSaveError,
    PredictionError,
    TrainingDataError,
)
from .evaluation import (
    EvaluationResult,
    PerClassMetrics,
    TrainingSplit,
    split_training_data,
)
from .features import extract_feature_tokens
from .results import ClassProbability, PredictionResult

__all__ = [
    "DEFAULT_RANDOM_STATE",
    "MIN_DISTINCT_LABELS",
    "MIN_EXAMPLES_PER_CLASS",
    "SUPPORTED_LABELS",
    "ClassProbability",
    "ConflictingTrainingLabelsError",
    "EmptyTrainingDataError",
    "EvaluationResult",
    "InsufficientEvaluationDataError",
    "InsufficientTrainingDataError",
    "InvalidLabelError",
    "InvalidTrainingExampleError",
    "MLError",
    "MLClassifier",
    "MLDependencyError",
    "MLModelConfig",
    "ModelConfigurationError",
    "ModelLoadError",
    "ModelNotTrainedError",
    "ModelPersistenceError",
    "ModelSaveError",
    "PerClassMetrics",
    "PredictionError",
    "PredictionResult",
    "TrainingDataError",
    "TrainingDataset",
    "TrainingExample",
    "TrainingSplit",
    "extract_feature_tokens",
    "prepare_training_data",
    "split_training_data",
]
