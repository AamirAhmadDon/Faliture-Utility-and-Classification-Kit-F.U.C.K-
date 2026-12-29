"""Tests for reproducible splitting and held-out evaluation."""

from __future__ import annotations

import math
from collections.abc import Callable

import pytest

from fuckkit import (
    EmptyTrainingDataError,
    EvaluationResult,
    InsufficientEvaluationDataError,
    MLClassifier,
    ModelConfigurationError,
    TrainingExample,
    prepare_training_data,
    split_training_data,
)


def _minimal_examples() -> list[TrainingExample]:
    return [
        TrainingExample.from_description(
            "connection refused", "network_connectivity"
        ),
        TrainingExample.from_description(
            "socket reset", "network_connectivity"
        ),
        TrainingExample.from_description("request timeout", "timeout"),
        TrainingExample.from_description("deadline exceeded", "timeout"),
    ]


def test_split_is_reproducible_stratified_and_complete(
    synthetic_training_examples: Callable[[], list[TrainingExample]],
) -> None:
    pytest.importorskip("sklearn")
    dataset = prepare_training_data(synthetic_training_examples())

    first = split_training_data(dataset, test_size=0.25, random_state=123)
    second = split_training_data(dataset, test_size=0.25, random_state=123)

    assert first == second
    assert first.random_state == 123
    assert first.train_size == 18
    assert first.test_size == 6
    assert first.train_size + first.test_size == dataset.size

    train_set = set(first.train_examples)
    test_set = set(first.test_examples)
    assert train_set.isdisjoint(test_set)
    assert train_set | test_set == set(dataset.examples)
    assert {example.label for example in first.train_examples} == set(
        dataset.labels
    )
    assert {example.label for example in first.test_examples} == set(
        dataset.labels
    )
    assert [example.label for example in first.train_examples].count(
        "timeout"
    ) == 5
    assert [example.label for example in first.test_examples].count(
        "timeout"
    ) == 1


def test_split_preserves_original_relative_order(
    synthetic_training_examples: Callable[[], list[TrainingExample]],
) -> None:
    pytest.importorskip("sklearn")
    dataset = prepare_training_data(synthetic_training_examples())
    split = split_training_data(dataset, test_size=0.25, random_state=123)
    index = {
        example: position
        for position, example in enumerate(dataset.examples)
    }

    train_positions = [index[example] for example in split.train_examples]
    test_positions = [index[example] for example in split.test_examples]
    assert train_positions == sorted(train_positions)
    assert test_positions == sorted(test_positions)


def test_split_accepts_minimal_dataset_with_enough_test_fraction() -> None:
    pytest.importorskip("sklearn")
    split = split_training_data(
        _minimal_examples(), test_size=0.5, random_state=42
    )

    assert split.train_size == 2
    assert split.test_size == 2
    assert [example.label for example in split.train_examples] == [
        "network_connectivity",
        "timeout",
    ]
    assert [example.label for example in split.test_examples] == [
        "network_connectivity",
        "timeout",
    ]


def test_split_rejects_dataset_too_small_for_stratification() -> None:
    pytest.importorskip("sklearn")

    with pytest.raises(InsufficientEvaluationDataError) as exc_info:
        split_training_data(
            _minimal_examples(), test_size=0.25, random_state=42
        )
    assert "too small" in str(exc_info.value)
    assert "fit()" in str(exc_info.value)


@pytest.mark.parametrize(
    "bad_test_size",
    [0, 1, -0.1, 1.1, math.nan, math.inf, "0.25", True, None],
)
def test_split_rejects_invalid_test_size(bad_test_size: object) -> None:
    pytest.importorskip("sklearn")
    with pytest.raises(ModelConfigurationError):
        split_training_data(
            _minimal_examples(),
            test_size=bad_test_size,  # type: ignore[arg-type]
            random_state=42,
        )


@pytest.mark.parametrize(
    "bad_seed",
    [-1, True, False, 1.5, "42", 2**32],
)
def test_split_rejects_invalid_random_state(bad_seed: object) -> None:
    pytest.importorskip("sklearn")
    with pytest.raises(ModelConfigurationError):
        split_training_data(
            _minimal_examples(),
            test_size=0.5,
            random_state=bad_seed,  # type: ignore[arg-type]
        )


def test_split_validates_training_data() -> None:
    with pytest.raises(EmptyTrainingDataError):
        split_training_data([], test_size=0.5)


def test_fit_and_evaluate_returns_consistent_structured_metrics(
    synthetic_training_examples: Callable[[], list[TrainingExample]],
) -> None:
    pytest.importorskip("sklearn")
    dataset = prepare_training_data(synthetic_training_examples())
    model = MLClassifier()

    result = model.fit_and_evaluate(
        dataset, test_size=0.25, random_state=42
    )

    assert isinstance(result, EvaluationResult)
    assert model.is_trained is True
    assert result.train_size == 18
    assert result.test_size == 6
    assert result.random_state == 42
    assert result.labels == dataset.labels
    assert 0.0 <= result.accuracy <= 1.0
    for metric in (
        result.macro_precision,
        result.macro_recall,
        result.macro_f1,
        result.weighted_precision,
        result.weighted_recall,
        result.weighted_f1,
    ):
        assert 0.0 <= metric <= 1.0

    assert tuple(
        metrics.label for metrics in result.per_class_metrics
    ) == result.labels
    assert sum(
        metrics.support for metrics in result.per_class_metrics
    ) == result.test_size
    assert all(
        metrics.support >= 1 for metrics in result.per_class_metrics
    )
    for metrics in result.per_class_metrics:
        assert 0.0 <= metrics.precision <= 1.0
        assert 0.0 <= metrics.recall <= 1.0
        assert 0.0 <= metrics.f1 <= 1.0

    matrix = result.confusion_matrix
    assert len(matrix) == len(result.labels)
    assert all(len(row) == len(result.labels) for row in matrix)
    assert all(isinstance(value, int) for row in matrix for value in row)
    assert sum(sum(row) for row in matrix) == result.test_size
    assert [
        sum(row) for row in matrix
    ] == [metrics.support for metrics in result.per_class_metrics]
    diagonal = sum(matrix[index][index] for index in range(len(matrix)))
    assert result.accuracy == pytest.approx(diagonal / result.test_size)
    assert result.macro_precision == pytest.approx(
        sum(metrics.precision for metrics in result.per_class_metrics)
        / len(result.per_class_metrics)
    )
    assert result.macro_recall == pytest.approx(
        sum(metrics.recall for metrics in result.per_class_metrics)
        / len(result.per_class_metrics)
    )
    assert result.macro_f1 == pytest.approx(
        sum(metrics.f1 for metrics in result.per_class_metrics)
        / len(result.per_class_metrics)
    )
    total_support = sum(
        metrics.support for metrics in result.per_class_metrics
    )
    assert result.weighted_precision == pytest.approx(
        sum(
            metrics.precision * metrics.support
            for metrics in result.per_class_metrics
        )
        / total_support
    )


def test_fit_evaluate_is_reproducible_and_retains_training_split_model(
    synthetic_training_examples: Callable[[], list[TrainingExample]],
) -> None:
    pytest.importorskip("sklearn")
    examples = synthetic_training_examples()
    dataset = prepare_training_data(examples)
    split = split_training_data(dataset, test_size=0.25, random_state=42)

    first_model = MLClassifier()
    first_result = first_model.fit_and_evaluate(
        dataset, test_size=0.25, random_state=42
    )
    second_model = MLClassifier()
    second_result = second_model.fit_and_evaluate(
        examples, test_size=0.25, random_state=42
    )
    expected_model = MLClassifier().fit(
        split.train_examples, random_state=42
    )

    assert first_result == second_result
    assert first_result.train_size == split.train_size
    assert first_result.test_size == split.test_size
    sample = "gateway timeout exceeded after retry"
    assert first_model.predict(sample) == second_model.predict(sample)
    assert first_model.predict(sample).as_dict() == pytest.approx(
        expected_model.predict(sample).as_dict()
    )


def test_insufficient_evaluation_data_does_not_change_classifier_state(
    synthetic_training_examples: Callable[[], list[TrainingExample]],
) -> None:
    pytest.importorskip("sklearn")
    untrained = MLClassifier()
    with pytest.raises(InsufficientEvaluationDataError):
        untrained.fit_and_evaluate(
            _minimal_examples(), test_size=0.25, random_state=42
        )
    assert untrained.is_trained is False
    assert untrained.classes is None

    trained = MLClassifier().fit(
        synthetic_training_examples(), random_state=42
    )
    original_classes = trained.classes
    before = trained.predict("socket wait ended at timeout=5000ms")
    with pytest.raises(InsufficientEvaluationDataError):
        trained.fit_and_evaluate(
            _minimal_examples(), test_size=0.25, random_state=42
        )
    assert trained.is_trained is True
    assert trained.classes == original_classes
    assert trained.predict("socket wait ended at timeout=5000ms") == before


def test_fit_and_evaluate_validates_configuration_before_training() -> None:
    pytest.importorskip("sklearn")
    model = MLClassifier()

    with pytest.raises(ModelConfigurationError):
        model.fit_and_evaluate(
            _minimal_examples(), test_size=0.0, random_state=42
        )
    with pytest.raises(ModelConfigurationError):
        model.fit_and_evaluate(
            _minimal_examples(), test_size=0.5, random_state=True
        )
    assert model.is_trained is False
