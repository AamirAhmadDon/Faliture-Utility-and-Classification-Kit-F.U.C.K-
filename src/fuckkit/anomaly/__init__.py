"""Optional unsupervised anomaly detection engine for FUCK™.

The anomaly package is independent of the deterministic rule engine and the
supervised ML classifier: it never invokes either classifier, uses no
classification labels or confidence values, and makes no combined decision.
It learns an unlabelled reference profile from caller-supplied descriptions,
preserves existing preprocessing tokens, collapses token-equivalent reference
descriptions, applies full-centroid TF-IDF profile features with an implicit
out-of-vocabulary subspace, calibrates one joint threshold from deterministic
out-of-fold scores before fitting the final isolation forest, and persists
artifacts only to explicit caller paths.

Importing this package or :mod:`fuckkit` does not import scikit-learn; the
optional dependency is loaded only when fitting, scoring, evaluating, or
artifact loading is performed. Install it with the existing ``ml`` extra:
``python -m pip install -e ".[ml]"``.
"""

from __future__ import annotations

from .config import DEFAULT_ANOMALY_RANDOM_STATE, AnomalyModelConfig
from .data import (
    MIN_REFERENCE_DESCRIPTIONS,
    ReferenceDataset,
    prepare_reference_data,
)
from .engine import AnomalyDetector
from .errors import (
    AnomalyConfigurationError,
    AnomalyDependencyError,
    AnomalyError,
    AnomalyEvaluationDataError,
    AnomalyFeatureError,
    AnomalyFitError,
    AnomalyLoadError,
    AnomalyModelNotTrainedError,
    AnomalyPersistenceError,
    AnomalyPredictionError,
    AnomalySaveError,
    EmptyAnomalyEvaluationDataError,
    EmptyReferenceDataError,
    InsufficientAnomalyEvaluationDataError,
    InsufficientReferenceDataError,
    InvalidAnomalyEvaluationExampleError,
    InvalidReferenceDescriptionError,
    ReferenceDataError,
)
from .evaluation import (
    AnomalyEvaluationExample,
    AnomalyEvaluationResult,
    evaluate_anomaly_detector,
)
from .features import extract_anomaly_feature_tokens
from .results import AnomalyResult, AnomalyStatus

__all__ = [
    "DEFAULT_ANOMALY_RANDOM_STATE",
    "MIN_REFERENCE_DESCRIPTIONS",
    "AnomalyConfigurationError",
    "AnomalyDependencyError",
    "AnomalyDetector",
    "AnomalyError",
    "AnomalyEvaluationDataError",
    "AnomalyEvaluationExample",
    "AnomalyEvaluationResult",
    "AnomalyFeatureError",
    "AnomalyFitError",
    "AnomalyLoadError",
    "AnomalyModelConfig",
    "AnomalyModelNotTrainedError",
    "AnomalyPersistenceError",
    "AnomalyPredictionError",
    "AnomalyResult",
    "AnomalySaveError",
    "AnomalyStatus",
    "EmptyAnomalyEvaluationDataError",
    "EmptyReferenceDataError",
    "InsufficientAnomalyEvaluationDataError",
    "InsufficientReferenceDataError",
    "InvalidAnomalyEvaluationExampleError",
    "InvalidReferenceDescriptionError",
    "ReferenceDataError",
    "ReferenceDataset",
    "evaluate_anomaly_detector",
    "extract_anomaly_feature_tokens",
    "prepare_reference_data",
]
