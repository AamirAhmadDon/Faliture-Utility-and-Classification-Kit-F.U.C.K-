"""Tests for supervised ML training and prediction."""

from __future__ import annotations

from collections.abc import Callable

import pytest

from fuckkit import (
    DescriptionTooLongError,
    EmptyDescriptionError,
    EmptyTrainingDataError,
    FailureCategory,
    FailureRecord,
    InvalidLabelError,
    MLClassifier,
    MLModelConfig,
    ModelConfigurationError,
    ModelNotTrainedError,
    NonAlphanumericDescriptionError,
    PredictionResult,
    TrainingDataError,
    TrainingExample,
    prepare_training_data,
)


def _fit_model(
    synthetic_training_examples: Callable[[], list[TrainingExample]],
    *,
    random_state: int | None = 42,
) -> MLClassifier:
    return MLClassifier().fit(
        synthetic_training_examples(),
        random_state=random_state,
    )


def test_untrained_classifier_state(tmp_path) -> None:
    model = MLClassifier()
    config = MLModelConfig(C=0.5)
    configured = MLClassifier(config)

    assert model.is_trained is False
    assert model.classes is None
    assert model.pipeline is None
    assert model.config == MLModelConfig()
    assert configured.config == config
    assert configured.config is config

    with pytest.raises(ModelNotTrainedError):
        model.predict("request timeout")
    with pytest.raises(ModelNotTrainedError):
        model.save(tmp_path / "model.fuckml")
    with pytest.raises(TypeError):
        MLClassifier(config="not-config")  # type: ignore[arg-type]


def test_fit_returns_self_and_predicts_unseen_technical_descriptions(
    synthetic_training_examples: Callable[[], list[TrainingExample]],
) -> None:
    pytest.importorskip("sklearn")
    examples = synthetic_training_examples()
    model = MLClassifier()

    returned = model.fit(examples, random_state=42)

    assert returned is model
    assert model.is_trained is True
    assert model.classes is not None
    assert len(model.classes) == 4
    assert set(model.classes) == {
        "application_runtime",
        "database_connectivity",
        "network_connectivity",
        "timeout",
    }

    unseen_cases = [
        (
            "SQLSTATE[08006] connection failed during migration",
            "database_connectivity",
        ),
        (
            "request hit timeout=5000ms while waiting for login",
            "timeout",
        ),
        (
            "NullPointerException in billing job",
            "application_runtime",
        ),
        (
            "ERR_CONNECTION_RESET from cache node",
            "network_connectivity",
        ),
    ]
    training_descriptions = {example.description for example in examples}
    for description, expected_category in unseen_cases:
        assert description not in training_descriptions
        result = model.predict(description)

        assert isinstance(result, PredictionResult)
        assert result.original_description == description
        assert result.category == expected_category
        assert set(result.as_dict()) == set(model.classes)
        assert len(result.probabilities) == len(model.classes)
        assert [
            entry.probability for entry in result.probabilities
        ] == sorted(
            (entry.probability for entry in result.probabilities),
            reverse=True,
        )
        assert all(
            entry.label in model.classes for entry in result.probabilities
        )
        assert sum(
            entry.probability for entry in result.probabilities
        ) == pytest.approx(1.0, abs=1e-6)
        assert all(
            0.0 <= entry.probability <= 1.0
            for entry in result.probabilities
        )
        assert result.confidence == pytest.approx(
            result.probability_for(result.category)
        )
        assert result.confidence == pytest.approx(
            max(entry.probability for entry in result.probabilities)
        )


def test_predict_accepts_failure_record_and_preserves_original(
    synthetic_training_examples: Callable[[], list[TrainingExample]],
) -> None:
    pytest.importorskip("sklearn")
    model = _fit_model(synthetic_training_examples)
    record = FailureRecord.from_description(
        "  SQLSTATE[08006] database connection failed  \n"
    )

    from_record = model.predict(record)
    from_string = model.predict(
        "  SQLSTATE[08006] database connection failed  \n"
    )

    assert from_record.original_description == record.original_description
    assert from_string.original_description == (
        "  SQLSTATE[08006] database connection failed  \n"
    )
    assert from_record.category == from_string.category
    assert from_record.as_dict() == pytest.approx(from_string.as_dict())


@pytest.mark.parametrize(
    ("source", "error_type"),
    [
        ("", EmptyDescriptionError),
        ("   \t\n", EmptyDescriptionError),
        ("!!! --- ???", NonAlphanumericDescriptionError),
        ("a" * 10_001, DescriptionTooLongError),
        (123, TypeError),
        (None, TypeError),
        ({"description": "request timeout"}, TypeError),
        (b"request timeout", TypeError),
    ],
)
def test_predict_rejects_invalid_inputs_without_breaking_model(
    synthetic_training_examples: Callable[[], list[TrainingExample]],
    source: object,
    error_type: type[Exception],
) -> None:
    pytest.importorskip("sklearn")
    model = _fit_model(synthetic_training_examples)

    with pytest.raises(error_type):
        model.predict(source)  # type: ignore[arg-type]

    assert model.is_trained is True
    follow_up = model.predict("gateway timeout exceeded")
    assert follow_up.category in model.classes


def test_fit_validation_failure_keeps_previous_model(
    synthetic_training_examples: Callable[[], list[TrainingExample]],
) -> None:
    pytest.importorskip("sklearn")
    model = _fit_model(synthetic_training_examples)
    original_classes = model.classes
    before = model.predict("gateway timeout exceeded")

    with pytest.raises(EmptyTrainingDataError):
        model.fit([])
    with pytest.raises(InvalidLabelError):
        model.fit(
            [
                TrainingExample("request timeout", "timeout"),
                TrainingExample("deadline exceeded", "not_a_label"),
            ]
        )
    with pytest.raises(TypeError):
        model.fit(123)  # type: ignore[arg-type]

    assert model.is_trained is True
    assert model.classes == original_classes
    after = model.predict("gateway timeout exceeded")
    assert after.category == before.category
    assert after.as_dict() == pytest.approx(before.as_dict())


def test_unfittable_training_data_raises_explicit_error_and_keeps_state(
    synthetic_training_examples: Callable[[], list[TrainingExample]],
) -> None:
    pytest.importorskip("sklearn")
    stopword_only = [
        TrainingExample("the and", "timeout"),
        TrainingExample("this that", "timeout"),
        TrainingExample("we are", "network_connectivity"),
        TrainingExample("they were", "network_connectivity"),
    ]

    fresh = MLClassifier()
    with pytest.raises(TrainingDataError) as fresh_exc:
        fresh.fit(stopword_only)
    assert "failed to fit classifier" in str(fresh_exc.value)
    assert fresh.is_trained is False
    assert fresh.pipeline is None

    with pytest.raises(TrainingDataError):
        fresh.fit_and_evaluate(stopword_only, test_size=0.5, random_state=42)
    assert fresh.is_trained is False

    trained = _fit_model(synthetic_training_examples)
    original_classes = trained.classes
    before = trained.predict("gateway timeout exceeded")
    with pytest.raises(TrainingDataError):
        trained.fit(stopword_only)
    with pytest.raises(TrainingDataError):
        trained.fit_and_evaluate(
            stopword_only, test_size=0.5, random_state=42
        )
    assert trained.is_trained is True
    assert trained.classes == original_classes
    after = trained.predict("gateway timeout exceeded")
    assert after.category == before.category
    assert after.as_dict() == pytest.approx(before.as_dict())


def test_fit_accepts_prepared_dataset_and_generator(
    synthetic_training_examples: Callable[[], list[TrainingExample]],
) -> None:
    pytest.importorskip("sklearn")
    examples = synthetic_training_examples()
    dataset = prepare_training_data(examples)

    from_dataset = MLClassifier().fit(dataset, random_state=5)
    from_generator = MLClassifier().fit(
        (example for example in examples), random_state=5
    )

    sample = "socket wait ended at timeout=5000ms"
    first = from_dataset.predict(sample)
    second = from_generator.predict(sample)
    assert first.category == second.category
    assert first.as_dict() == pytest.approx(second.as_dict())


def test_training_is_reproducible_with_same_seed(
    synthetic_training_examples: Callable[[], list[TrainingExample]],
) -> None:
    pytest.importorskip("sklearn")
    examples = synthetic_training_examples()
    first_model = MLClassifier().fit(examples, random_state=17)
    second_model = MLClassifier().fit(examples, random_state=17)

    assert first_model.classes == second_model.classes
    for text in (
        "SQLSTATE[08006] connection failure",
        "operation timed out with timeout=5000ms",
        "traceback in worker",
    ):
        first = first_model.predict(text)
        second = second_model.predict(text)
        assert first.category == second.category
        assert first.as_dict() == pytest.approx(second.as_dict())


def test_fit_supports_valid_configuration_variants(
    synthetic_training_examples: Callable[[], list[TrainingExample]],
) -> None:
    pytest.importorskip("sklearn")
    config = MLModelConfig(
        C=0.5,
        max_features=100,
        ngram_range=(1, 2),
        class_weight=None,
        max_iter=500,
    )
    model = MLClassifier(config).fit(
        synthetic_training_examples(),
        random_state=None,
    )

    result = model.predict("database connection refused")
    assert model.config == config
    assert model.pipeline is not None
    vocabulary = model.pipeline.named_steps["tfidf"].vocabulary_
    assert 0 < len(vocabulary) <= 100
    assert any(" " in feature for feature in vocabulary)
    assert result.category in model.classes
    assert sum(entry.probability for entry in result.probabilities) == (
        pytest.approx(1.0, abs=1e-6)
    )


@pytest.mark.parametrize(
    "bad_seed",
    [-1, True, False, 1.5, "42", 2**32],
)
def test_fit_rejects_invalid_random_state(
    synthetic_training_examples: Callable[[], list[TrainingExample]],
    bad_seed: object,
) -> None:
    pytest.importorskip("sklearn")
    model = MLClassifier()

    with pytest.raises(ModelConfigurationError):
        model.fit(
            synthetic_training_examples(),
            random_state=bad_seed,  # type: ignore[arg-type]
        )

    assert model.is_trained is False


def test_training_handles_class_imbalance_with_balanced_weight() -> None:
    pytest.importorskip("sklearn")
    examples = [
        TrainingExample.from_description(
            f"request timeout attempt {index}", "timeout"
        )
        for index in range(10)
    ]
    examples.extend(
        [
            TrainingExample.from_description(
                "connection refused by endpoint", "network_connectivity"
            ),
            TrainingExample.from_description(
                "network unreachable", "network_connectivity"
            ),
            TrainingExample.from_description(
                "database connection failed", "database_connectivity"
            ),
            TrainingExample.from_description(
                "database unreachable", "database_connectivity"
            ),
        ]
    )

    model = MLClassifier().fit(examples, random_state=3)

    assert model.config.class_weight == "balanced"
    assert model.classes is not None
    assert len(model.classes) == 3
    result = model.predict("request timeout")
    assert set(result.as_dict()) == {
        "timeout",
        "network_connectivity",
        "database_connectivity",
    }
    assert sum(entry.probability for entry in result.probabilities) == (
        pytest.approx(1.0, abs=1e-6)
    )


def test_ml_workflow_never_invokes_rule_engine(
    synthetic_training_examples: Callable[[], list[TrainingExample]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("sklearn")
    from fuckkit.rules import RuleEngine

    def fail_rule_evaluation(self, preprocessing_result):
        raise AssertionError("ML engine must not invoke RuleEngine")

    monkeypatch.setattr(RuleEngine, "evaluate", fail_rule_evaluation)

    examples = synthetic_training_examples()
    model = MLClassifier()
    evaluation = model.fit_and_evaluate(
        examples, test_size=0.25, random_state=42
    )
    prediction = model.predict(examples[0].description)

    assert evaluation.test_size == 6
    assert prediction.category in model.classes
