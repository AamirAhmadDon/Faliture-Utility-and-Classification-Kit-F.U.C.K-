"""Tests for anomaly public API exposure and full workflow integration."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest

import fuckkit
import fuckkit.anomaly as anomaly
from fuckkit import (
    DEFAULT_RULES,
    AnomalyDetector,
    AnomalyEvaluationExample,
    AnomalyError,
    AnomalyDependencyError,
    AnomalyConfigurationError,
    AnomalyFeatureError,
    AnomalyFitError,
    AnomalyEvaluationDataError,
    AnomalyLoadError,
    AnomalyModelNotTrainedError,
    AnomalyPersistenceError,
    AnomalyPredictionError,
    AnomalySaveError,
    RuleEngine,
    FailureCategory,
    preprocess,
)
from fuckkit.ml import MLClassifier, MLModelConfig, TrainingExample

EXISTING_PUBLIC_NAMES = {
    "DEFAULT_RULES",
    "DEFAULT_STOPWORDS",
    "MAX_DESCRIPTION_LENGTH",
    "ClassificationResult",
    "ClassificationRule",
    "ClassificationStatus",
    "DescriptionTooLongError",
    "DescriptionValidationError",
    "EmptyDescriptionError",
    "FailureCategory",
    "FailureRecord",
    "NonAlphanumericDescriptionError",
    "PreprocessingResult",
    "RuleEngine",
    "RuleMatch",
    "__version__",
    "extract_keywords",
    "normalize_description",
    "preprocess",
    "tokenize",
    "validate_description",
}


def test_public_imports_expose_anomaly_api_and_preserve_existing() -> None:
    assert fuckkit.__version__ == "0.1.0"
    assert len(fuckkit.__all__) == len(set(fuckkit.__all__))
    assert EXISTING_PUBLIC_NAMES <= set(fuckkit.__all__)
    assert len(anomaly.__all__) == len(set(anomaly.__all__))
    assert set(anomaly.__all__) <= set(fuckkit.__all__)

    for name in fuckkit.__all__:
        assert hasattr(fuckkit, name), f"missing top-level export: {name}"
    for name in anomaly.__all__:
        assert hasattr(anomaly, name), f"missing anomaly export: {name}"
        assert getattr(fuckkit, name) is getattr(anomaly, name)


def test_anomaly_error_hierarchy() -> None:
    for error_type in (
        AnomalyDependencyError,
        AnomalyConfigurationError,
        AnomalyFeatureError,
        AnomalyFitError,
        AnomalyEvaluationDataError,
        AnomalyLoadError,
        AnomalyModelNotTrainedError,
        AnomalyPersistenceError,
        AnomalyPredictionError,
        AnomalySaveError,
    ):
        assert issubclass(error_type, AnomalyError)
    assert issubclass(AnomalyDependencyError, ImportError)
    assert issubclass(AnomalyConfigurationError, ValueError)
    assert issubclass(AnomalyFeatureError, ValueError)
    assert issubclass(AnomalyFitError, RuntimeError)
    assert issubclass(AnomalyModelNotTrainedError, RuntimeError)
    assert issubclass(AnomalyPredictionError, RuntimeError)
    assert issubclass(AnomalyPersistenceError, OSError)
    assert issubclass(AnomalyLoadError, AnomalyPersistenceError)
    assert issubclass(AnomalySaveError, AnomalyPersistenceError)
    assert issubclass(AnomalyEvaluationDataError, ValueError)


def test_full_anomaly_workflow_and_existing_engine_regression(
    synthetic_anomaly_references: Callable[[], list[str]],
    tmp_path: Path,
) -> None:
    pytest.importorskip("sklearn")
    references = synthetic_anomaly_references()
    detector = anomaly.AnomalyDetector(
        anomaly.AnomalyModelConfig(n_estimators=50, random_state=9)
    ).fit(references)

    normal = detector.predict(
        "HTTP 503 from gateway while routing request to billing service"
    )
    unusual = detector.predict(
        "ERR_CONNECTION_RESET while reading upstream response"
    )
    assert normal.status is anomaly.AnomalyStatus.NORMAL
    assert unusual.status is anomaly.AnomalyStatus.ANOMALY
    assert unusual.anomaly_score > normal.anomaly_score

    evaluation = detector.evaluate(
        [
            AnomalyEvaluationExample.from_description(
                normal.original_description, False
            ),
            AnomalyEvaluationExample.from_description(
                unusual.original_description, True
            ),
            AnomalyEvaluationExample.from_description(
                "SQLSTATE[08006] database connection failed to host 10.0.0.1",
                True,
            ),
        ]
    )
    assert evaluation.confusion_matrix == ((1, 0), (0, 2))
    assert evaluation.f1 == pytest.approx(1.0)

    artifact = tmp_path / "workflow.fuckanomaly"
    detector.save(artifact)
    restored = anomaly.AnomalyDetector.load(artifact)
    assert restored.predict(unusual.original_description) == unusual

    # Existing deterministic rule and preprocessing behavior stays unchanged.
    rule_result = RuleEngine(DEFAULT_RULES).evaluate(
        preprocess("Database connection refused")
    )
    assert rule_result.category == "database_connectivity"
    assert preprocess("HTTP 404 on 10.0.0.1").keywords == (
        "HTTP",
        "404",
        "10.0.0.1",
    )

    # Existing supervised ML API still imports and constructs independently.
    assert MLModelConfig().C == 1.0
    assert MLClassifier().pipeline is None
    example = TrainingExample.from_description(
        "connection refused", FailureCategory.NETWORK_CONNECTIVITY
    )
    assert example.label == FailureCategory.NETWORK_CONNECTIVITY
