"""Deterministic tests for anomaly config, data, features, and inference."""

from __future__ import annotations

import builtins
import subprocess
import sys
from collections.abc import Callable
from dataclasses import FrozenInstanceError

import pytest

from fuckkit import (
    DEFAULT_RULES,
    AnomalyConfigurationError,
    AnomalyDependencyError,
    AnomalyEvaluationDataError,
    AnomalyEvaluationExample,
    AnomalyFeatureError,
    AnomalyModelConfig,
    AnomalyModelNotTrainedError,
    AnomalyPredictionError,
    AnomalyStatus,
    AnomalyResult,
    AnomalyDetector as TopLevelAnomalyDetector,
    EmptyAnomalyEvaluationDataError,
    EmptyReferenceDataError,
    FailureRecord,
    InsufficientAnomalyEvaluationDataError,
    InsufficientReferenceDataError,
    InvalidAnomalyEvaluationExampleError,
    InvalidReferenceDescriptionError,
    ReferenceDataError,
    ReferenceDataset,
    evaluate_anomaly_detector,
    extract_anomaly_feature_tokens,
    prepare_reference_data,
    preprocess,
    validate_description,
)
from fuckkit.anomaly.engine import AnomalyDetector
from fuckkit import MLClassifier, RuleEngine


def _fit_reference_detector(
    references: Callable[[], list[str]],
    config: AnomalyModelConfig | None = None,
) -> AnomalyDetector:
    return AnomalyDetector(config).fit(references())


def test_config_defaults_validation_and_immutability() -> None:
    config = AnomalyModelConfig()
    assert config.n_estimators == 100
    assert config.max_samples == "auto"
    assert config.contamination == 0.05
    assert config.random_state == 42

    with pytest.raises(FrozenInstanceError):
        config.n_estimators = 10  # type: ignore[misc]

    valid_variants = (
        AnomalyModelConfig(
            n_estimators=1,
            max_samples=5,
            contamination=0.5,
            random_state=None,
        ),
        AnomalyModelConfig(
            n_estimators=10,
            max_samples=0.25,
            contamination=0.25,
            random_state=0,
        ),
        AnomalyModelConfig(
            n_estimators=10,
            max_samples=1.0,
            contamination="auto",
            random_state=2**32 - 1,
        ),
    )
    assert valid_variants[0].random_state is None
    assert valid_variants[1].contamination == 0.25
    assert valid_variants[2].max_samples == 1.0


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("n_estimators", 0),
        ("n_estimators", -1),
        ("n_estimators", True),
        ("n_estimators", 2.0),
        ("n_estimators", "10"),
        ("max_samples", 0),
        ("max_samples", -2),
        ("max_samples", True),
        ("max_samples", 0.0),
        ("max_samples", 1.5),
        ("max_samples", float("nan")),
        ("max_samples", float("inf")),
        ("max_samples", "all"),
        ("contamination", 0.0),
        ("contamination", -0.1),
        ("contamination", 0.51),
        ("contamination", float("nan")),
        ("contamination", float("inf")),
        ("contamination", True),
        ("contamination", "none"),
        ("random_state", -1),
        ("random_state", 2**32),
        ("random_state", True),
        ("random_state", 1.5),
        ("random_state", "42"),
    ],
)
def test_config_rejects_invalid_values(field: str, value: object) -> None:
    with pytest.raises(AnomalyConfigurationError):
        AnomalyModelConfig(**{field: value})  # type: ignore[arg-type]


def test_reference_data_accepts_strings_and_records_and_deduplicates() -> None:
    raw = [
        "  SQLSTATE[08006] database connection failed  ",
        FailureRecord.from_description(
            "SQLSTATE[08006] database connection failed"
        ),
        "HTTP 404 from gateway while routing request",
        "HTTP 404 from gateway while routing request",
        FailureRecord.from_description(
            "ERR_CONNECTION_RESET while reading upstream response"
        ),
        "timeout=5000ms observed on 10.0.0.1",
        "NullPointerException in billing worker",
    ]
    dataset = prepare_reference_data(raw)

    assert isinstance(dataset, ReferenceDataset)
    assert dataset.size == 5
    assert len(dataset) == 5
    assert dataset.duplicates_removed == 2
    assert dataset.descriptions == (
        "SQLSTATE[08006] database connection failed",
        "HTTP 404 from gateway while routing request",
        "ERR_CONNECTION_RESET while reading upstream response",
        "timeout=5000ms observed on 10.0.0.1",
        "NullPointerException in billing worker",
    )
    revalidated = prepare_reference_data(dataset)
    assert revalidated.descriptions == dataset.descriptions
    assert revalidated.duplicates_removed == 0


def test_reference_data_rejects_empty_invalid_and_insufficient() -> None:
    with pytest.raises(TypeError):
        prepare_reference_data(
            "single description"  # type: ignore[arg-type]
        )
    with pytest.raises(TypeError):
        prepare_reference_data(123)  # type: ignore[arg-type]
    with pytest.raises(EmptyReferenceDataError):
        prepare_reference_data([])
    with pytest.raises(InsufficientReferenceDataError):
        prepare_reference_data(["one", "two", "three", "four"])
    with pytest.raises(InsufficientReferenceDataError):
        prepare_reference_data(["one", "one", "two", "three", "four"])
    with pytest.raises(InvalidReferenceDescriptionError):
        prepare_reference_data(["ok", "   "])
    with pytest.raises(InvalidReferenceDescriptionError):
        prepare_reference_data(["ok", "!!!"])
    with pytest.raises(InvalidReferenceDescriptionError):
        prepare_reference_data(["ok", 123])  # type: ignore[list-item]
    with pytest.raises(InvalidReferenceDescriptionError):
        prepare_reference_data(
            [
                "ok",
                FailureRecord(
                    original_description="bad",
                    validated_description=" ",
                ),
            ]
        )
    assert issubclass(InvalidReferenceDescriptionError, ReferenceDataError)
    assert issubclass(EmptyReferenceDataError, ReferenceDataError)
    assert issubclass(InsufficientReferenceDataError, ReferenceDataError)


def test_feature_tokens_preserve_technical_terms_and_casefold() -> None:
    source = (
        "HTTP 404 ERR_CONNECTION_RESET SQLSTATE[08006] "
        "NullPointerException timeout=5000ms 10.0.0.1"
    )
    expected = tuple(
        keyword.casefold() for keyword in preprocess(source).keywords
    )
    tokens = extract_anomaly_feature_tokens(source)

    assert tokens == expected
    assert tokens == (
        "http",
        "404",
        "err_connection_reset",
        "sqlstate[08006]",
        "nullpointerexception",
        "timeout=5000ms",
        "10.0.0.1",
    )
    assert "and" not in extract_anomaly_feature_tokens(
        "HTTP and 404"
    )
    record = FailureRecord.from_description(
        "  HTTP 404 ERR_CONNECTION_RESET\nSQLSTATE[08006] "
        "NullPointerException timeout=5000ms 10.0.0.1  "
    )
    assert extract_anomaly_feature_tokens(record) == tokens


def test_feature_tokens_validate_input() -> None:
    with pytest.raises(TypeError):
        extract_anomaly_feature_tokens(123)  # type: ignore[arg-type]
    with pytest.raises(Exception):
        extract_anomaly_feature_tokens("   ")
    with pytest.raises(Exception):
        extract_anomaly_feature_tokens("!!!")


def test_untrained_detector_requires_fit_or_load(
    tmp_path,
) -> None:
    detector = AnomalyDetector()
    assert detector.is_trained is False
    assert detector.reference_size is None
    assert detector.vocabulary_size is None
    assert detector.score_threshold is None
    assert detector.isolation_threshold is None
    assert detector.novelty_threshold is None
    assert detector.algorithm == "tfidf_profile_isolation_forest"

    with pytest.raises(AnomalyModelNotTrainedError):
        detector.predict("HTTP 404 page not found")
    with pytest.raises(AnomalyModelNotTrainedError):
        detector.evaluate([])
    with pytest.raises(AnomalyModelNotTrainedError):
        detector.save(tmp_path / "untrained.fuckanomaly")
    with pytest.raises(AnomalyModelNotTrainedError):
        evaluate_anomaly_detector(detector, [])


def test_detector_config_type_validation() -> None:
    with pytest.raises(TypeError):
        AnomalyDetector("bad")  # type: ignore[arg-type]
    assert TopLevelAnomalyDetector is AnomalyDetector


def test_fit_sets_profile_metadata_and_is_reproducible(
    synthetic_anomaly_references: Callable[[], list[str]],
) -> None:
    pytest.importorskip("sklearn")
    refs = synthetic_anomaly_references()
    config = AnomalyModelConfig(
        n_estimators=40,
        max_samples=8,
        contamination=0.1,
        random_state=7,
    )
    detector = AnomalyDetector(config)
    returned = detector.fit(refs)

    assert returned is detector
    assert detector.is_trained is True
    assert detector.config is config
    assert detector.reference_size == len(refs)
    assert detector.vocabulary_size is not None
    assert detector.vocabulary_size > 0
    assert detector.score_threshold == 1.0
    assert detector.isolation_threshold is not None
    assert detector.isolation_threshold > 0.0
    assert detector.novelty_threshold is not None
    assert detector.novelty_threshold > 0.0

    other = AnomalyDetector(config).fit(refs)
    for text in (
        "HTTP 404 from catalog service while loading missing product",
        "quantum flux capacitor exploded in kitchen sink",
    ):
        first = detector.predict(text)
        second = other.predict(text)
        assert first == second
        assert first.anomaly_score == second.anomaly_score
        assert first.status is second.status


def test_fit_rejects_insufficient_reference_data_and_keeps_state(
    synthetic_anomaly_references: Callable[[], list[str]],
) -> None:
    pytest.importorskip("sklearn")
    detector = _fit_reference_detector(synthetic_anomaly_references)
    before = detector.predict(
        "HTTP 404 from catalog service while loading missing product"
    )

    with pytest.raises(ReferenceDataError):
        detector.fit(["one", "one", "two"])

    assert detector.is_trained is True
    assert detector.predict(
        "HTTP 404 from catalog service while loading missing product"
    ) == before


def test_fit_reports_invalid_and_featureless_references() -> None:
    pytest.importorskip("sklearn")
    invalid_refs = [
        "SQLSTATE[08006] database connection failed",
        "HTTP 404 from gateway",
        "ERR_CONNECTION_RESET while reading upstream response",
        "timeout=5000ms observed on 10.0.0.1",
        "   ",
    ]
    with pytest.raises(InvalidReferenceDescriptionError):
        AnomalyDetector().fit(invalid_refs)

    featureless_refs = [
        "the and of",
        "a or but",
        "this that these",
        "is are was",
        "he she it",
    ]
    with pytest.raises(AnomalyFeatureError):
        AnomalyDetector().fit(featureless_refs)


def test_fit_validates_max_samples_against_reference_size(
    synthetic_anomaly_references: Callable[[], list[str]],
) -> None:
    pytest.importorskip("sklearn")
    refs = synthetic_anomaly_references()
    detector = AnomalyDetector(
        AnomalyModelConfig(max_samples=len(refs) + 1)
    )
    with pytest.raises(AnomalyConfigurationError):
        detector.fit(refs)
    assert detector.is_trained is False

    larger_refs = refs + [
        "HTTP 500 from billing service while processing invoice",
        "HTTP 502 from billing service while loading account page",
        "HTTP 504 from billing service while waiting for ledger",
        "HTTP 403 from ledger service while checking export scope",
        "HTTP 429 from ledger service while limiting batch requests",
    ]
    trained = AnomalyDetector(
        AnomalyModelConfig(max_samples=len(refs) + 1)
    ).fit(larger_refs)
    before = trained.predict("HTTP 404 from catalog service")
    with pytest.raises(AnomalyConfigurationError):
        trained.fit(refs)
    assert trained.is_trained
    assert trained.reference_size == len(larger_refs)
    assert trained.predict("HTTP 404 from catalog service") == before


def test_fit_supports_contamination_auto_and_max_samples_fraction(
    synthetic_anomaly_references: Callable[[], list[str]],
) -> None:
    pytest.importorskip("sklearn")
    refs = synthetic_anomaly_references()
    detector = AnomalyDetector(
        AnomalyModelConfig(
            n_estimators=25,
            max_samples=0.5,
            contamination="auto",
            random_state=3,
        )
    ).fit(refs)
    assert detector.is_trained
    result = detector.predict(
        "HTTP 404 from catalog service while loading missing product"
    )
    assert result.is_anomaly is False


def test_prediction_supports_strings_and_records_and_preserves_original(
    synthetic_anomaly_references: Callable[[], list[str]],
) -> None:
    pytest.importorskip("sklearn")
    detector = _fit_reference_detector(synthetic_anomaly_references)
    raw = "  HTTP 404 from catalog service while loading missing product  "
    string_result = detector.predict(raw)
    record = FailureRecord.from_description(raw)
    record_result = detector.predict(record)

    assert isinstance(string_result, AnomalyResult)
    assert string_result.original_description == raw
    assert record_result.original_description == record.original_description
    assert string_result.anomaly_score == record_result.anomaly_score
    assert string_result.status is record_result.status
    assert string_result.is_anomaly is False
    with pytest.raises(FrozenInstanceError):
        string_result.status = AnomalyStatus.ANOMALY  # type: ignore[misc]

    with pytest.raises(TypeError):
        detector.predict(123)  # type: ignore[arg-type]
    with pytest.raises(Exception):
        detector.predict("   ")
    with pytest.raises(Exception):
        detector.predict("!!!")
    with pytest.raises(Exception):
        detector.predict("x" * 10_001)
    with pytest.raises(AnomalyFeatureError):
        detector.predict("the and of")


def test_result_fields_score_semantics_and_decision_invariants(
    synthetic_anomaly_references: Callable[[], list[str]],
) -> None:
    pytest.importorskip("sklearn")
    refs = synthetic_anomaly_references()
    config = AnomalyModelConfig(
        n_estimators=100,
        contamination=0.05,
        random_state=42,
    )
    detector = AnomalyDetector(config).fit(refs)
    normal = detector.predict(
        "HTTP 503 from gateway while routing request to billing service"
    )
    unusual = detector.predict(
        "ERR_CONNECTION_RESET while reading upstream response"
    )
    all_unseen = detector.predict(
        "quantum flux capacitor exploded in kitchen sink"
    )

    for result in (normal, unusual, all_unseen):
        assert result.config == config
        assert result.reference_size == len(refs)
        assert result.score_threshold == 1.0
        assert result.algorithm == "tfidf_profile_isolation_forest"
        assert result.status in (
            AnomalyStatus.NORMAL,
            AnomalyStatus.ANOMALY,
        )
        assert result.is_anomaly is (
            result.status is AnomalyStatus.ANOMALY
        )
        assert result.is_anomaly is (
            result.anomaly_score > result.score_threshold
        )
        expected = max(
            result.isolation_score / result.isolation_threshold,
            result.profile_novelty / result.novelty_threshold,
        )
        assert result.anomaly_score == pytest.approx(expected)
        assert 0.0 <= result.profile_novelty <= 1.0
        assert not hasattr(result, "probability")
        assert not hasattr(result, "category")
        assert not hasattr(result, "confidence")

    assert normal.is_anomaly is False
    assert normal.anomaly_score <= 1.0
    assert unusual.is_anomaly is True
    assert unusual.anomaly_score > 1.0
    assert all_unseen.is_anomaly is True
    assert all_unseen.anomaly_score >= unusual.anomaly_score
    assert all_unseen.anomaly_score > normal.anomaly_score
    assert all_unseen.profile_novelty == pytest.approx(1.0)


def test_prediction_reuses_fitted_vectorizer_and_does_not_refit(
    synthetic_anomaly_references: Callable[[], list[str]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("sklearn")
    detector = _fit_reference_detector(synthetic_anomaly_references)
    state = detector._state
    assert state is not None
    vectorizer = state.vectorizer
    original_model_id = id(state.model)
    query = "HTTP 404 from catalog service while loading missing product"
    first = detector.predict(query)

    def fail_fit(*args, **kwargs):
        raise AssertionError("vectorizer must not be refitted")

    monkeypatch.setattr(vectorizer, "fit", fail_fit)
    monkeypatch.setattr(vectorizer, "fit_transform", fail_fit)
    second = detector.predict(query)

    assert first == second
    assert detector._state.vectorizer is vectorizer
    assert id(detector._state.model) == original_model_id


def test_prediction_wraps_model_and_transform_failures(
    synthetic_anomaly_references: Callable[[], list[str]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("sklearn")
    detector = _fit_reference_detector(synthetic_anomaly_references)
    state = detector._state
    assert state is not None

    def fail_score(self, features):
        raise RuntimeError("simulated score failure")

    with monkeypatch.context() as patch:
        patch.setattr(type(state.model), "score_samples", fail_score)
        with pytest.raises(AnomalyPredictionError):
            detector.predict("HTTP 404 from catalog service")

    def nan_score(self, features):
        return [float("nan")]

    with monkeypatch.context() as patch:
        patch.setattr(type(state.model), "score_samples", nan_score)
        with pytest.raises(AnomalyPredictionError):
            detector.predict("HTTP 404 from catalog service")

    def fail_transform(self, documents):
        raise RuntimeError("simulated transform failure")

    with monkeypatch.context() as patch:
        patch.setattr(type(state.vectorizer), "transform", fail_transform)
        with pytest.raises(AnomalyFeatureError):
            detector.predict("HTTP 404 from catalog service")


def test_import_and_non_fitting_operations_do_not_import_sklearn() -> None:
    script = (
        "import sys\n"
        "import fuckkit\n"
        "import fuckkit.anomaly as anomaly\n"
        "assert 'sklearn' not in sys.modules\n"
        "assert anomaly.AnomalyModelConfig().contamination == 0.05\n"
        "anomaly.AnomalyDetector()\n"
        "anomaly.extract_anomaly_feature_tokens(\n"
        "    'HTTP 404 on 10.0.0.1'\n"
        ")\n"
        "anomaly.prepare_reference_data(\n"
        "    ['HTTP 404', 'ERR_CONNECTION_RESET',\n"
        "     'SQLSTATE[08006]', 'NullPointerException',\n"
        "     'timeout=5000ms']\n"
        ")\n"
        "try:\n"
        "    anomaly.AnomalyDetector().predict('HTTP 404')\n"
        "except anomaly.AnomalyModelNotTrainedError:\n"
        "    pass\n"
        "else:\n"
        "    raise AssertionError('expected untrained error')\n"
        "assert 'sklearn' not in sys.modules\n"
        "print('ok')\n"
    )
    completed = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    assert completed.stdout.strip() == "ok"


def test_missing_sklearn_raises_explicit_dependency_error(
    synthetic_anomaly_references: Callable[[], list[str]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real_import = builtins.__import__

    def blocked_import(
        name, globals=None, locals=None, fromlist=(), level=0
    ):
        if name == "sklearn" or name.startswith("sklearn."):
            raise ImportError("simulated missing scikit-learn")
        return real_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", blocked_import)
    detector = AnomalyDetector()
    with pytest.raises(AnomalyDependencyError) as exc_info:
        detector.fit(synthetic_anomaly_references())
    assert ".[ml]" in str(exc_info.value)
    assert isinstance(exc_info.value, ImportError)
    assert detector.is_trained is False


def test_anomaly_detection_does_not_invoke_classification_engines(
    synthetic_anomaly_references: Callable[[], list[str]],
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("sklearn")

    def fail(*args, **kwargs):
        raise AssertionError("classification engine must not be invoked")

    monkeypatch.setattr(MLClassifier, "fit", fail)
    monkeypatch.setattr(MLClassifier, "fit_and_evaluate", fail)
    monkeypatch.setattr(MLClassifier, "predict", fail)
    monkeypatch.setattr(RuleEngine, "evaluate", fail)

    detector = _fit_reference_detector(synthetic_anomaly_references)
    result = detector.predict(
        "ERR_CONNECTION_RESET while reading upstream response"
    )
    assert result.is_anomaly is True
    evaluation = detector.evaluate(
        [
            AnomalyEvaluationExample.from_description(
                "HTTP 404 from catalog service while loading missing product",
                False,
            ),
            AnomalyEvaluationExample.from_description(
                "ERR_CONNECTION_RESET while reading upstream response",
                True,
            ),
        ]
    )
    assert evaluation.example_count == 2
    artifact = tmp_path / "independent.fuckanomaly"
    detector.save(artifact)
    loaded = AnomalyDetector.load(artifact)
    assert loaded.predict(
        "ERR_CONNECTION_RESET while reading upstream response"
    ) == result


# Evaluation tests are grouped here so synthetic fixtures stay together.
def _evaluation_examples() -> list[AnomalyEvaluationExample]:
    return [
        AnomalyEvaluationExample.from_description(
            "HTTP 503 from gateway while routing request to billing service",
            False,
        ),
        AnomalyEvaluationExample.from_description(
            "HTTP 404 from catalog service while loading missing product",
            False,
        ),
        AnomalyEvaluationExample.from_description(
            "ERR_CONNECTION_RESET while reading upstream response",
            True,
        ),
        AnomalyEvaluationExample.from_description(
            "SQLSTATE[08006] database connection failed to host 10.0.0.1",
            True,
        ),
        AnomalyEvaluationExample.from_description(
            "NullPointerException in billing worker after timeout=5000ms",
            True,
        ),
    ]


def test_evaluation_requires_independent_labelled_examples(
    synthetic_anomaly_references: Callable[[], list[str]],
) -> None:
    pytest.importorskip("sklearn")
    detector = _fit_reference_detector(synthetic_anomaly_references)

    with pytest.raises(TypeError):
        detector.evaluate(
            AnomalyEvaluationExample(
                "HTTP 404", False
            )  # type: ignore[arg-type]
        )
    with pytest.raises(EmptyAnomalyEvaluationDataError):
        detector.evaluate([])
    with pytest.raises(InsufficientAnomalyEvaluationDataError):
        detector.evaluate(
            [AnomalyEvaluationExample("HTTP 404", False)]
        )
    with pytest.raises(InsufficientAnomalyEvaluationDataError):
        detector.evaluate(
            [AnomalyEvaluationExample("HTTP 404", True)]
        )
    with pytest.raises(InvalidAnomalyEvaluationExampleError):
        detector.evaluate([("HTTP 404", True)])  # type: ignore[list-item]
    with pytest.raises(InvalidAnomalyEvaluationExampleError):
        detector.evaluate(
            [
                AnomalyEvaluationExample("   ", False),
                AnomalyEvaluationExample("HTTP 404", True),
            ]
        )
    with pytest.raises(InvalidAnomalyEvaluationExampleError):
        detector.evaluate(
            [
                AnomalyEvaluationExample(
                    "HTTP 404", 1  # type: ignore[arg-type]
                ),
                AnomalyEvaluationExample("HTTP 500", True),
            ]
        )
    with pytest.raises(AnomalyEvaluationDataError):
        detector.evaluate(
            [
                AnomalyEvaluationExample("HTTP 404", False),
                AnomalyEvaluationExample("HTTP 404", True),
            ]
        )
    with pytest.raises(InvalidAnomalyEvaluationExampleError):
        AnomalyEvaluationExample.from_description("   ", False)
    with pytest.raises(InvalidAnomalyEvaluationExampleError):
        AnomalyEvaluationExample.from_description(
            "HTTP 404", 1  # type: ignore[arg-type]
        )


def test_evaluation_computes_metrics_on_controlled_synthetic_examples(
    synthetic_anomaly_references: Callable[[], list[str]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("sklearn")
    detector = _fit_reference_detector(synthetic_anomaly_references)
    examples = _evaluation_examples()

    def fail_fit(*args, **kwargs):
        raise AssertionError("evaluation must not refit the detector")

    monkeypatch.setattr(AnomalyDetector, "fit", fail_fit)
    result = detector.evaluate(examples)
    repeated = detector.evaluate(examples)

    assert result == repeated
    assert result.example_count == 5
    assert result.normal_count == 2
    assert result.anomaly_count == 3
    assert result.confusion_matrix == ((2, 0), (0, 3))
    assert result.precision == pytest.approx(1.0)
    assert result.recall == pytest.approx(1.0)
    assert result.f1 == pytest.approx(1.0)
    assert result.roc_auc == pytest.approx(1.0)
    assert result.average_precision == pytest.approx(1.0)
    assert result.score_threshold == 1.0

    # Exact duplicate examples are de-duplicated deterministically.
    duplicated = examples + examples[:2]
    assert detector.evaluate(duplicated) == result


def test_evaluation_manual_metrics_match_predictions_on_controlled_fixture(
    synthetic_anomaly_references: Callable[[], list[str]],
) -> None:
    pytest.importorskip("sklearn")
    detector = _fit_reference_detector(synthetic_anomaly_references)
    examples = _evaluation_examples()
    # Deliberately flip independent synthetic labels to exercise all cells.
    examples[0] = AnomalyEvaluationExample.from_description(
        examples[0].description, True
    )
    examples[2] = AnomalyEvaluationExample.from_description(
        examples[2].description, False
    )
    result = detector.evaluate(examples)
    outcomes = [
        (example.is_anomaly, detector.predict(example.description).is_anomaly)
        for example in examples
    ]
    tn = sum(1 for truth, pred in outcomes if not truth and not pred)
    fp = sum(1 for truth, pred in outcomes if not truth and pred)
    fn = sum(1 for truth, pred in outcomes if truth and not pred)
    tp = sum(1 for truth, pred in outcomes if truth and pred)
    assert result.confusion_matrix == ((tn, fp), (fn, tp))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = (
        2.0 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0
    )
    assert result.precision == pytest.approx(precision)
    assert result.recall == pytest.approx(recall)
    assert result.f1 == pytest.approx(f1)
    assert 0.0 <= result.roc_auc <= 1.0
    assert 0.0 <= result.average_precision <= 1.0


def test_fitted_vocabulary_preserves_technical_tokens() -> None:
    pytest.importorskip("sklearn")
    references = [
        "HTTP 404 from gateway to 10.0.0.1",
        "ERR_CONNECTION_RESET from peer 10.0.0.2",
        "SQLSTATE[08006] database connection failed",
        "NullPointerException in billing worker",
        "timeout=5000ms exceeded while waiting",
        "HTTP 404 returned after timeout=5000ms",
    ]
    detector = AnomalyDetector(
        AnomalyModelConfig(contamination=0.1)
    ).fit(references)
    state = detector._state
    assert state is not None
    vocabulary = set(state.vectorizer.vocabulary_)
    assert {
        "http",
        "404",
        "err_connection_reset",
        "sqlstate[08006]",
        "nullpointerexception",
        "timeout=5000ms",
        "10.0.0.1",
    } <= vocabulary
    result = detector.predict("HTTP 404 timeout=5000ms from 10.0.0.1")
    assert result.original_description == (
        "HTTP 404 timeout=5000ms from 10.0.0.1"
    )
    assert result.status in (
        AnomalyStatus.NORMAL,
        AnomalyStatus.ANOMALY,
    )


def test_missing_dependency_on_prediction_after_fit(
    synthetic_anomaly_references: Callable[[], list[str]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("sklearn")
    detector = _fit_reference_detector(synthetic_anomaly_references)
    real_import = builtins.__import__

    def blocked_import(
        name, globals=None, locals=None, fromlist=(), level=0
    ):
        if name == "sklearn" or name.startswith("sklearn."):
            raise ImportError("simulated missing scikit-learn")
        return real_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", blocked_import)
    with pytest.raises(AnomalyDependencyError):
        detector.predict("HTTP 404 from catalog service")


def test_preprocessing_regression_behavior_unchanged() -> None:
    result = preprocess("HTTP 404 on 10.0.0.1")
    assert result.keywords == ("HTTP", "404", "10.0.0.1")
    assert validate_description("  timeout=5000ms  ") == "timeout=5000ms"
    engine_result = RuleEngine(DEFAULT_RULES).evaluate(
        preprocess("Database connection refused")
    )
    assert engine_result.category == "database_connectivity"
    assert MLClassifier().pipeline is None
