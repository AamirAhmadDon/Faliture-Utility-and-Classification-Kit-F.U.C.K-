"""Tests for ML configuration, prediction results, and errors."""

from __future__ import annotations

import math
from dataclasses import FrozenInstanceError

import pytest

from fuckkit import (
    ClassProbability,
    ConflictingTrainingLabelsError,
    EmptyTrainingDataError,
    EvaluationResult,
    InsufficientEvaluationDataError,
    InsufficientTrainingDataError,
    InvalidLabelError,
    InvalidTrainingExampleError,
    MLError,
    MLDependencyError,
    MLModelConfig,
    ModelConfigurationError,
    ModelLoadError,
    ModelNotTrainedError,
    ModelPersistenceError,
    ModelSaveError,
    PerClassMetrics,
    PredictionError,
    PredictionResult,
    TrainingDataError,
)


def test_exception_hierarchy() -> None:
    assert issubclass(MLError, Exception)
    assert issubclass(MLDependencyError, MLError)
    assert issubclass(MLDependencyError, ImportError)
    assert issubclass(TrainingDataError, MLError)
    assert issubclass(TrainingDataError, ValueError)
    for error_type in (
        EmptyTrainingDataError,
        InvalidTrainingExampleError,
        InvalidLabelError,
        ConflictingTrainingLabelsError,
        InsufficientTrainingDataError,
        InsufficientEvaluationDataError,
    ):
        assert issubclass(error_type, TrainingDataError)
    assert issubclass(
        InsufficientEvaluationDataError, InsufficientTrainingDataError
    )
    assert issubclass(ModelConfigurationError, MLError)
    assert issubclass(ModelConfigurationError, ValueError)
    assert issubclass(ModelNotTrainedError, MLError)
    assert issubclass(ModelNotTrainedError, RuntimeError)
    assert issubclass(PredictionError, MLError)
    assert issubclass(PredictionError, RuntimeError)
    assert issubclass(ModelPersistenceError, MLError)
    assert issubclass(ModelPersistenceError, OSError)
    assert issubclass(ModelSaveError, ModelPersistenceError)
    assert issubclass(ModelLoadError, ModelPersistenceError)


def test_model_config_defaults() -> None:
    config = MLModelConfig()

    assert config.C == 1.0
    assert isinstance(config.C, float)
    assert config.max_features is None
    assert config.ngram_range == (1, 1)
    assert config.class_weight == "balanced"
    assert config.max_iter == 1000


def test_model_config_accepts_valid_custom_values() -> None:
    config = MLModelConfig(
        C=2,
        max_features=500,
        ngram_range=(1, 2),
        class_weight=None,
        max_iter=250,
    )

    assert config.C == 2.0
    assert isinstance(config.C, float)
    assert config.max_features == 500
    assert config.ngram_range == (1, 2)
    assert config.class_weight is None
    assert config.max_iter == 250


def test_model_config_is_immutable() -> None:
    config = MLModelConfig()
    with pytest.raises(FrozenInstanceError):
        config.C = 2.0  # type: ignore[misc]


@pytest.mark.parametrize(
    "value",
    [0, -1, float("nan"), float("inf"), float("-inf"), "1.0", True, None],
)
def test_model_config_rejects_invalid_C(value: object) -> None:
    with pytest.raises(ModelConfigurationError):
        MLModelConfig(C=value)  # type: ignore[arg-type]


@pytest.mark.parametrize("value", [0, -5, 1.5, True, "10"])
def test_model_config_rejects_invalid_max_features(value: object) -> None:
    with pytest.raises(ModelConfigurationError):
        MLModelConfig(max_features=value)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "value",
    [
        (0, 1),
        (2, 1),
        (1,),
        (1, 2, 3),
        (1, 2.0),
        (1, True),
        [1, 2],
        None,
    ],
)
def test_model_config_rejects_invalid_ngram_range(value: object) -> None:
    with pytest.raises(ModelConfigurationError):
        MLModelConfig(ngram_range=value)  # type: ignore[arg-type]


@pytest.mark.parametrize("value", ["auto", "BALANCED", "", 1, {}, []])
def test_model_config_rejects_invalid_class_weight(value: object) -> None:
    with pytest.raises(ModelConfigurationError):
        MLModelConfig(class_weight=value)  # type: ignore[arg-type]


@pytest.mark.parametrize("value", [0, -1, True, 1.5, "1000", None])
def test_model_config_rejects_invalid_max_iter(value: object) -> None:
    with pytest.raises(ModelConfigurationError):
        MLModelConfig(max_iter=value)  # type: ignore[arg-type]


def test_class_probability_validation_and_normalization() -> None:
    entry = ClassProbability(label="timeout", probability=1)
    assert entry.probability == 1.0
    assert isinstance(entry.probability, float)

    with pytest.raises(TypeError):
        ClassProbability(label=123, probability=0.5)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        ClassProbability(label="unknown", probability=0.5)
    with pytest.raises(TypeError):
        ClassProbability(label="timeout", probability=True)
    with pytest.raises(TypeError):
        ClassProbability(
            label="timeout",
            probability="0.5",  # type: ignore[arg-type]
        )
    for bad_probability in (-0.01, 1.01, math.nan, math.inf):
        with pytest.raises(ValueError):
            ClassProbability(label="timeout", probability=bad_probability)


def test_prediction_result_properties_and_methods() -> None:
    probabilities = (
        ClassProbability("timeout", 0.7),
        ClassProbability("network_connectivity", 0.3),
    )
    result = PredictionResult(
        original_description="  request timeout  ",
        category="timeout",
        probabilities=probabilities,
    )

    assert result.original_description == "  request timeout  "
    assert result.category == "timeout"
    assert result.probabilities == probabilities
    assert result.confidence == 0.7
    assert result.probability_for("network_connectivity") == 0.3
    assert result.as_dict() == {
        "timeout": 0.7,
        "network_connectivity": 0.3,
    }
    mapping = result.as_dict()
    mapping["timeout"] = 0.0
    assert result.confidence == 0.7

    with pytest.raises(KeyError):
        result.probability_for("database_connectivity")


def test_prediction_result_validation() -> None:
    entry = ClassProbability("timeout", 0.7)

    with pytest.raises(TypeError):
        PredictionResult(123, "timeout", (entry,))  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        PredictionResult("desc", 123, (entry,))  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        PredictionResult("desc", "unknown", (entry,))
    with pytest.raises(TypeError):
        PredictionResult("desc", "timeout", [entry])  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        PredictionResult(
            "desc",
            "timeout",
            (("timeout", 0.7),),  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError):
        PredictionResult("desc", "timeout", ())
    with pytest.raises(ValueError):
        PredictionResult(
            "desc",
            "timeout",
            (
                ClassProbability("timeout", 0.4),
                ClassProbability("timeout", 0.6),
            ),
        )
    with pytest.raises(ValueError):
        PredictionResult(
            "desc",
            "timeout",
            (ClassProbability("network_connectivity", 1.0),),
        )


def test_per_class_metrics_validation() -> None:
    metrics = PerClassMetrics(
        label="timeout",
        precision=1,
        recall=0.5,
        f1=0.666,
        support=2,
    )
    assert metrics.precision == 1.0
    assert metrics.recall == 0.5
    assert metrics.f1 == 0.666
    assert metrics.support == 2

    with pytest.raises(TypeError):
        PerClassMetrics(
            "timeout",
            "bad",  # type: ignore[arg-type]
            0.5,
            0.5,
            1,
        )
    with pytest.raises(ValueError):
        PerClassMetrics("unknown", 0.5, 0.5, 0.5, 1)
    with pytest.raises(ValueError):
        PerClassMetrics("timeout", 1.2, 0.5, 0.5, 1)
    with pytest.raises(ValueError):
        PerClassMetrics("timeout", 0.5, -0.1, 0.5, 1)
    with pytest.raises(ValueError):
        PerClassMetrics("timeout", 0.5, 0.5, 0.5, -1)
    with pytest.raises(TypeError):
        PerClassMetrics("timeout", 0.5, 0.5, 0.5, True)


def test_evaluation_result_validation() -> None:
    labels = ("network_connectivity", "timeout")
    per_class = (
        PerClassMetrics("network_connectivity", 1.0, 1.0, 1.0, 1),
        PerClassMetrics("timeout", 1.0, 1.0, 1.0, 1),
    )
    result = EvaluationResult(
        train_size=2,
        test_size=2,
        random_state=42,
        labels=labels,
        accuracy=1.0,
        macro_precision=1.0,
        macro_recall=1.0,
        macro_f1=1.0,
        weighted_precision=1.0,
        weighted_recall=1.0,
        weighted_f1=1.0,
        per_class_metrics=per_class,
        confusion_matrix=((1, 0), (0, 1)),
    )
    assert result.accuracy == 1.0
    assert result.labels == labels

    with pytest.raises(ValueError):
        EvaluationResult(
            train_size=0,
            test_size=2,
            random_state=42,
            labels=labels,
            accuracy=1.0,
            macro_precision=1.0,
            macro_recall=1.0,
            macro_f1=1.0,
            weighted_precision=1.0,
            weighted_recall=1.0,
            weighted_f1=1.0,
            per_class_metrics=per_class,
            confusion_matrix=((1, 0), (0, 1)),
        )
    with pytest.raises(ValueError):
        EvaluationResult(
            train_size=2,
            test_size=2,
            random_state=42,
            labels=labels,
            accuracy=1.5,
            macro_precision=1.0,
            macro_recall=1.0,
            macro_f1=1.0,
            weighted_precision=1.0,
            weighted_recall=1.0,
            weighted_f1=1.0,
            per_class_metrics=per_class,
            confusion_matrix=((1, 0), (0, 1)),
        )
    with pytest.raises(ValueError):
        EvaluationResult(
            train_size=2,
            test_size=2,
            random_state=42,
            labels=labels,
            accuracy=1.0,
            macro_precision=1.0,
            macro_recall=1.0,
            macro_f1=1.0,
            weighted_precision=1.0,
            weighted_recall=1.0,
            weighted_f1=1.0,
            per_class_metrics=per_class,
            confusion_matrix=((1, 0),),
        )
