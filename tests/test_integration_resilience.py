"""Sprint 13 edge-case, resilience, determinism, and stress tests."""

from __future__ import annotations

import json
import subprocess
import sys
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path

import pytest

import fuckkit
from fuckkit import (
    DEFAULT_RULES,
    OPTIONAL_STAGES,
    STAGE_ORDER,
    AnomalyDependencyError,
    AnomalyDetector,
    AnomalyModelConfig,
    AnomalyModelNotTrainedError,
    AnomalyPredictionError,
    ClassificationStatus,
    DescriptionTooLongError,
    DuplicateHypothesisError,
    EmptyReferenceDataError,
    EmptyTrainingDataError,
    Evidence,
    EvidenceRole,
    EvidenceType,
    FailureAnalysisPipeline,
    FailureAnalysisResult,
    FailureCategory,
    FailurePolicy,
    FailureRecord,
    HypothesisEvidence,
    InsufficientReferenceDataError,
    InsufficientTrainingDataError,
    InvalidAnalysisResultError,
    InvalidReasoningResultError,
    InvalidStageResultError,
    MLClassifier,
    MLDependencyError,
    ModelNotTrainedError,
    PipelineConfig,
    PipelineStage,
    PredictionResult,
    ReasoningResult,
    RootCauseHypothesis,
    RootCauseReasoner,
    RootCauseReporter,
    RuleEngine,
    StageReason,
    StageStatus,
    TrainingExample,
    prepare_training_data,
    preprocess,
    report_from_json,
    report_to_json,
)

DESCRIPTION = "SQLSTATE[08006] database connection failed to host 10.0.0.5"


def _training_examples() -> list[TrainingExample]:
    return [
        TrainingExample.from_description(
            "SQLSTATE[08006] database connection failed to host 10.0.0.1",
            FailureCategory.DATABASE_CONNECTIVITY,
        ),
        TrainingExample.from_description(
            "SQLSTATE[08006] database link failure during query",
            FailureCategory.DATABASE_CONNECTIVITY,
        ),
        TrainingExample.from_description(
            "JDBC connection refused by database server",
            FailureCategory.DATABASE_CONNECTIVITY,
        ),
        TrainingExample.from_description(
            "database connection pool exhausted on host",
            FailureCategory.DATABASE_CONNECTIVITY,
        ),
        TrainingExample.from_description(
            "request timed out waiting for upstream response",
            FailureCategory.TIMEOUT,
        ),
        TrainingExample.from_description(
            "deadline exceeded during downstream call",
            FailureCategory.TIMEOUT,
        ),
        TrainingExample.from_description(
            "gateway timeout exceeded after retry",
            FailureCategory.TIMEOUT,
        ),
        TrainingExample.from_description(
            "read operation timed out before response",
            FailureCategory.TIMEOUT,
        ),
    ]


def _reference_descriptions() -> list[str]:
    return [
        "HTTP 503 from gateway while routing request to catalog service",
        "HTTP 502 from gateway while routing request to orders service",
        "HTTP 504 from gateway while waiting for inventory service",
        "HTTP 500 from catalog service while loading product page",
        "HTTP 500 from orders service while loading checkout page",
        "HTTP 503 from search service while indexing catalog",
        "HTTP 429 from gateway while rate limiting client requests",
        "HTTP 401 from gateway while checking authentication token",
        "HTTP 403 from gateway while checking authorization scope",
        "HTTP 404 from catalog service while loading missing product",
        "HTTP 404 from orders service while loading missing invoice",
        "HTTP 404 from gateway while routing unknown endpoint",
    ]


@pytest.fixture(scope="module")
def trained_classifier() -> MLClassifier:
    pytest.importorskip("sklearn")
    return MLClassifier().fit(prepare_training_data(_training_examples()))


@pytest.fixture(scope="module")
def fitted_anomaly_detector() -> AnomalyDetector:
    pytest.importorskip("sklearn")
    config = AnomalyModelConfig(n_estimators=50, random_state=42)
    return AnomalyDetector(config).fit(_reference_descriptions())


def _hypotheses(
    count: int = 2,
) -> tuple[RootCauseHypothesis, ...]:
    support = Evidence(
        evidence_id="ev-support",
        evidence_type=EvidenceType.LOG,
        content="Synthetic supporting observation.",
        source="sprint13-resilience-test",
    )
    against = Evidence(
        evidence_id="ev-against",
        evidence_type=EvidenceType.METRIC,
        content="Synthetic contradicting observation.",
        source="sprint13-resilience-test",
    )
    contextual = Evidence(
        evidence_id="ev-context",
        evidence_type=EvidenceType.TRACE,
        content="Synthetic contextual observation.",
        source="sprint13-resilience-test",
    )
    result: list[RootCauseHypothesis] = []
    for index in range(count):
        if index % 4 == 0:
            links = (
                HypothesisEvidence(evidence=support, role=EvidenceRole.SUPPORTS),
                HypothesisEvidence(
                    evidence=against, role=EvidenceRole.CONTRADICTS
                ),
            )
        elif index % 4 == 1:
            links = (
                HypothesisEvidence(evidence=support, role=EvidenceRole.SUPPORTS),
            )
        elif index % 4 == 2:
            links = (
                HypothesisEvidence(
                    evidence=against, role=EvidenceRole.CONTRADICTS
                ),
            )
        elif index % 4 == 3:
            links = (
                HypothesisEvidence(
                    evidence=contextual, role=EvidenceRole.CONTEXTUAL
                ),
            )
        else:
            links = ()
        result.append(
            RootCauseHypothesis(
                hypothesis_id=f"hyp-{index:03d}",
                description=f"Synthetic candidate hypothesis {index}.",
                evidence=links,
            )
        )
    return tuple(result)


# ---------------------------------------------------------------------------
# Input boundaries, Unicode, technical strings, and whitespace invariance
# ---------------------------------------------------------------------------


def test_maximum_length_boundary_and_normalization_provenance() -> None:
    body = ("Database connection refused after retry; " * 300)[:10000]
    assert len(body) == 10000
    raw = "  \n" + body + "\t  "
    assert len(raw) > 10000

    result = FailureAnalysisPipeline().analyze(raw)

    assert result.failure_record.original_description == raw
    assert result.failure_record.validated_description == body
    assert len(result.failure_record.validated_description) == 10000
    assert result.preprocessing_result.original_description == raw
    assert result.preprocessing_result.validated_description == body
    classification = result.classification_result
    assert classification is not None
    assert classification.original_description == raw
    assert classification.status is ClassificationStatus.MATCHED
    assert classification.category == "database_connectivity"

    with pytest.raises(DescriptionTooLongError):
        FailureAnalysisPipeline().analyze(body + "x")
    with pytest.raises(DescriptionTooLongError):
        FailureAnalysisPipeline().analyze("  " + body + "x  ")


def test_unicode_and_technical_descriptions_preserve_original_text() -> None:
    cases = [
        (
            "  数据库连接失败 10.0.0.1  ",
            "数据库连接失败 10.0.0.1",
            ("数据库连接失败", "10.0.0.1"),
        ),
        (
            "Ошибка подключения к базе данных",
            "Ошибка подключения к базе данных",
            ("Ошибка", "подключения", "к", "базе", "данных"),
        ),
        (
            "Database connection refused — café naïve",
            "Database connection refused — café naïve",
            ("Database", "connection", "refused", "café", "naïve"),
        ),
        (
            "HTTP 404 https://example.com/a/b?x=1 C:\\tmp\\file.txt",
            "HTTP 404 https://example.com/a/b?x=1 C:\\tmp\\file.txt",
            ("HTTP", "404", "https", "file.txt"),
        ),
    ]
    pipeline = FailureAnalysisPipeline()
    for raw, validated, expected_tokens in cases:
        result = pipeline.analyze(raw)
        preprocessing = result.preprocessing_result
        classification = result.classification_result
        assert result.failure_record.original_description == raw
        assert result.failure_record.validated_description == validated
        assert preprocessing.original_description == raw
        assert preprocessing.validated_description == validated
        for token in expected_tokens:
            assert token in preprocessing.tokens
        assert type(preprocessing) is type(preprocess(raw))
        assert classification is not None
        assert classification.original_description == raw
        assert type(classification).__name__ == "ClassificationResult"
        assert result.completed_stages == (
            PipelineStage.VALIDATION,
            PipelineStage.PREPROCESSING,
            PipelineStage.RULE_CLASSIFICATION,
        )

    accented = pipeline.analyze("Database connection refused — café naïve")
    assert accented.classification_result is not None
    assert accented.classification_result.category == "database_connectivity"

    tech = pipeline.analyze(
        "HTTP 404 https://example.com/a/b?x=1 C:\\tmp\\file.txt"
    )
    assert tech.classification_result is not None
    assert tech.classification_result.status is ClassificationStatus.UNMATCHED


def test_internal_whitespace_normalization_is_invariant_but_original_is_not() -> (
    None
):
    variants = [
        "Database connection refused",
        "  Database   connection\trefused \n",
        "Database\nconnection\r\nrefused",
    ]
    pipeline = FailureAnalysisPipeline()
    results = [pipeline.analyze(raw) for raw in variants]

    for raw, result in zip(variants, results):
        assert result.failure_record.original_description == raw
        assert result.preprocessing_result.original_description == raw
        assert (
            result.preprocessing_result.normalized_description
            == "Database connection refused"
        )
        assert result.preprocessing_result.tokens == (
            "Database",
            "connection",
            "refused",
        )
        assert result.preprocessing_result.keywords == (
            "Database",
            "connection",
            "refused",
        )
        classification = result.classification_result
        assert classification is not None
        assert classification.original_description == raw
        assert classification.status is ClassificationStatus.MATCHED
        assert classification.category == "database_connectivity"
        assert classification.matched_rule_id == "database-connection-refused"
        assert classification.observed_tokens == (
            "Database",
            "connection",
            "refused",
        )
        assert result.failure_record.validated_description == raw.strip()

    first = results[0].classification_result
    assert first is not None
    for result in results[1:]:
        classification = result.classification_result
        assert classification is not None
        assert replace(
            classification, original_description=first.original_description
        ) == first


def test_noncanonical_failure_record_input_is_revalidated_without_mutation() -> (
    None
):
    source = FailureRecord(
        original_description="  raw original text  ",
        validated_description="  Database connection refused  ",
    )
    result = FailureAnalysisPipeline().analyze(source)

    assert result.failure_record is not source
    assert result.failure_record.original_description == (
        "  raw original text  "
    )
    assert result.failure_record.validated_description == (
        "Database connection refused"
    )
    assert source.original_description == "  raw original text  "
    assert source.validated_description == "  Database connection refused  "
    assert result.preprocessing_result.original_description == (
        source.original_description
    )
    assert result.classification_result is not None
    assert result.classification_result.original_description == (
        source.original_description
    )


def test_unicode_and_technical_descriptions_run_full_pipeline(
    trained_classifier: MLClassifier,
    fitted_anomaly_detector: AnomalyDetector,
) -> None:
    pipeline = FailureAnalysisPipeline(
        PipelineConfig(OPTIONAL_STAGES),
        ml_classifier=trained_classifier,
        anomaly_detector=fitted_anomaly_detector,
    )
    hypotheses = _hypotheses(2)
    for raw in (
        "  数据库连接失败 10.0.0.1  ",
        "Ошибка подключения к базе данных",
        "Database connection refused — café naïve",
        "HTTP 404 https://example.com/a/b?x=1 C:\\tmp\\file.txt",
        "Database connection refused\n\tafter retry 3",
    ):
        result = pipeline.analyze(raw, hypotheses=hypotheses)
        assert result.completed_stages == STAGE_ORDER
        assert result.has_failures is False
        assert result.skipped_stages == ()
        assert result.unavailable_stages == ()
        assert result.failure_record.original_description == raw
        assert result.preprocessing_result.original_description == raw
        assert result.classification_result is not None
        assert result.classification_result.original_description == raw
        assert result.ml_prediction is not None
        assert result.ml_prediction.original_description == raw
        assert result.anomaly_result is not None
        assert result.anomaly_result.original_description == raw
        assert result.reasoning_result is not None
        assert result.root_cause_report is not None
        assert (
            report_from_json(report_to_json(result.root_cause_report))
            == result.root_cause_report
        )


# ---------------------------------------------------------------------------
# Insufficient real training/reference data and engine readiness hardening
# ---------------------------------------------------------------------------


def test_real_insufficient_data_failures_leave_engines_unavailable() -> None:
    classifier = MLClassifier()
    detector = AnomalyDetector()

    with pytest.raises(EmptyTrainingDataError):
        classifier.fit([])
    with pytest.raises(InsufficientTrainingDataError):
        classifier.fit(
            [
                TrainingExample.from_description(
                    "Database connection failed",
                    FailureCategory.DATABASE_CONNECTIVITY,
                )
            ]
        )
    with pytest.raises(EmptyReferenceDataError):
        detector.fit([])
    with pytest.raises(InsufficientReferenceDataError):
        detector.fit(
            [
                "HTTP 503 from gateway while routing request",
                "HTTP 502 from gateway while routing request",
            ]
        )

    assert classifier.is_trained is False
    assert classifier.pipeline is None
    assert detector.is_trained is False
    assert detector.reference_size is None

    hypotheses = _hypotheses(2)
    pipeline = FailureAnalysisPipeline(
        PipelineConfig(OPTIONAL_STAGES),
        ml_classifier=classifier,
        anomaly_detector=detector,
    )
    result = pipeline.analyze(DESCRIPTION, hypotheses=hypotheses)

    for stage in (
        PipelineStage.ML_CLASSIFICATION,
        PipelineStage.ANOMALY_DETECTION,
    ):
        stage_result = result.stage_for(stage)
        assert stage_result.status is StageStatus.UNAVAILABLE
        assert stage_result.reason is StageReason.ENGINE_NOT_READY
        assert stage_result.value is None
    assert result.failed_stages == ()
    assert result.has_failures is False
    assert result.completed_stages == (
        PipelineStage.VALIDATION,
        PipelineStage.PREPROCESSING,
        PipelineStage.RULE_CLASSIFICATION,
        PipelineStage.ROOT_CAUSE_REASONING,
        PipelineStage.ROOT_CAUSE_REPORTING,
    )
    assert result.ml_prediction is None
    assert result.anomaly_result is None
    assert result.root_cause_report is not None
    assert classifier.is_trained is False
    assert detector.is_trained is False


class _RaisingReadinessClassifier(MLClassifier):
    def __init__(self, error: BaseException) -> None:
        super().__init__()
        self._error = error

    @property
    def is_trained(self) -> bool:
        raise self._error


class _RaisingReadinessDetector(AnomalyDetector):
    def __init__(self, error: BaseException) -> None:
        super().__init__()
        self._error = error

    @property
    def is_trained(self) -> bool:
        raise self._error


def test_readiness_probe_errors_follow_failure_policy() -> None:
    ml_error = RuntimeError("classifier readiness probe failed")
    anomaly_error = RuntimeError("detector readiness probe failed")
    config = PipelineConfig(OPTIONAL_STAGES, failure_policy=FailurePolicy.RECORD)
    result = FailureAnalysisPipeline(
        config,
        ml_classifier=_RaisingReadinessClassifier(ml_error),
        anomaly_detector=_RaisingReadinessDetector(anomaly_error),
    ).analyze(DESCRIPTION, hypotheses=_hypotheses(1))

    ml_stage = result.stage_for(PipelineStage.ML_CLASSIFICATION)
    anomaly_stage = result.stage_for(PipelineStage.ANOMALY_DETECTION)
    assert ml_stage.status is StageStatus.FAILED
    assert ml_stage.reason is StageReason.ENGINE_ERROR
    assert ml_stage.error_type == "RuntimeError"
    assert ml_stage.error_message == "classifier readiness probe failed"
    assert "RuntimeError: classifier readiness probe failed" in (
        ml_stage.detail
    )
    assert anomaly_stage.status is StageStatus.FAILED
    assert anomaly_stage.reason is StageReason.ENGINE_ERROR
    assert anomaly_stage.error_type == "RuntimeError"
    assert anomaly_stage.error_message == "detector readiness probe failed"
    assert result.failed_stages == (
        PipelineStage.ML_CLASSIFICATION,
        PipelineStage.ANOMALY_DETECTION,
    )
    assert result.has_failures is True
    assert result.classification_result is not None
    assert result.reasoning_result is not None
    assert result.root_cause_report is not None

    raise_config = PipelineConfig(
        OPTIONAL_STAGES, failure_policy=FailurePolicy.RAISE
    )
    ml_pipeline = FailureAnalysisPipeline(
        raise_config,
        ml_classifier=_RaisingReadinessClassifier(ml_error),
    )
    with pytest.raises(RuntimeError) as ml_exc:
        ml_pipeline.analyze(DESCRIPTION, hypotheses=_hypotheses(1))
    assert ml_exc.value is ml_error

    anomaly_pipeline = FailureAnalysisPipeline(
        raise_config,
        anomaly_detector=_RaisingReadinessDetector(anomaly_error),
    )
    with pytest.raises(RuntimeError) as anomaly_exc:
        anomaly_pipeline.analyze(DESCRIPTION, hypotheses=_hypotheses(1))
    assert anomaly_exc.value is anomaly_error


@pytest.mark.parametrize("failure_policy", list(FailurePolicy))
def test_dependency_and_not_ready_errors_during_readiness_or_predict(
    failure_policy: FailurePolicy,
) -> None:
    class _DependencyReadinessClassifier(MLClassifier):
        @property
        def is_trained(self) -> bool:
            raise MLDependencyError("ml dependency vanished")

    class _DependencyReadinessDetector(AnomalyDetector):
        @property
        def is_trained(self) -> bool:
            raise AnomalyDependencyError("anomaly dependency vanished")

    class _BecomesUntrainedClassifier(MLClassifier):
        @property
        def is_trained(self) -> bool:
            return True

        def predict(self, source: object) -> PredictionResult:
            raise ModelNotTrainedError("model became untrained")

    class _BecomesUnfittedDetector(AnomalyDetector):
        @property
        def is_trained(self) -> bool:
            return True

        def predict(self, source: object) -> object:
            raise AnomalyModelNotTrainedError("detector became unfitted")

    config = PipelineConfig(OPTIONAL_STAGES, failure_policy=failure_policy)
    missing_deps = FailureAnalysisPipeline(
        config,
        ml_classifier=_DependencyReadinessClassifier(),
        anomaly_detector=_DependencyReadinessDetector(),
    ).analyze(DESCRIPTION, hypotheses=_hypotheses(1))
    for stage in (
        PipelineStage.ML_CLASSIFICATION,
        PipelineStage.ANOMALY_DETECTION,
    ):
        stage_result = missing_deps.stage_for(stage)
        assert stage_result.status is StageStatus.UNAVAILABLE
        assert stage_result.reason is StageReason.DEPENDENCY_UNAVAILABLE
        assert stage_result.value is None
    assert missing_deps.failed_stages == ()
    assert missing_deps.has_failures is False

    not_ready = FailureAnalysisPipeline(
        config,
        ml_classifier=_BecomesUntrainedClassifier(),
        anomaly_detector=_BecomesUnfittedDetector(),
    ).analyze(DESCRIPTION, hypotheses=_hypotheses(1))
    for stage, error_name in (
        (PipelineStage.ML_CLASSIFICATION, "ModelNotTrainedError"),
        (
            PipelineStage.ANOMALY_DETECTION,
            "AnomalyModelNotTrainedError",
        ),
    ):
        stage_result = not_ready.stage_for(stage)
        assert stage_result.status is StageStatus.UNAVAILABLE
        assert stage_result.reason is StageReason.ENGINE_NOT_READY
        assert stage_result.value is None
        assert error_name in stage_result.detail
    assert not_ready.failed_stages == ()
    assert not_ready.has_failures is False


# ---------------------------------------------------------------------------
# Root-cause hypothesis edge cases and engine failure classification
# ---------------------------------------------------------------------------


def test_empty_hypothesis_inputs_skip_reasoning_and_reporting() -> None:
    for hypotheses in ((), [], iter(()), (h for h in ())):
        result = FailureAnalysisPipeline(
            PipelineConfig(
                [
                    PipelineStage.ROOT_CAUSE_REASONING,
                    PipelineStage.ROOT_CAUSE_REPORTING,
                ]
            )
        ).analyze(DESCRIPTION, hypotheses=hypotheses)
        reasoning = result.stage_for(PipelineStage.ROOT_CAUSE_REASONING)
        reporting = result.stage_for(PipelineStage.ROOT_CAUSE_REPORTING)
        assert reasoning.status is StageStatus.SKIPPED
        assert reasoning.reason is StageReason.NO_HYPOTHESES
        assert reporting.status is StageStatus.SKIPPED
        assert reporting.reason is StageReason.PREREQUISITE_NOT_COMPLETED
        assert result.reasoning_result is None
        assert result.root_cause_report is None
        assert result.failed_stages == ()
        assert result.has_failures is False


@pytest.mark.parametrize("failure_policy", list(FailurePolicy))
def test_duplicate_hypotheses_propagate_before_engine_execution(
    failure_policy: FailurePolicy,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    first = _hypotheses(1)[0]
    calls: list[str] = []
    original_evaluate = RootCauseReasoner.evaluate
    original_generate = RootCauseReporter.generate

    def _evaluate(
        self: RootCauseReasoner, hypotheses: object
    ) -> ReasoningResult:
        calls.append("reasoning")
        return original_evaluate(self, hypotheses)  # type: ignore[arg-type]

    def _generate(self: RootCauseReporter, reasoning: object) -> object:
        calls.append("reporting")
        return original_generate(self, reasoning)  # type: ignore[arg-type]

    monkeypatch.setattr(RootCauseReasoner, "evaluate", _evaluate)
    monkeypatch.setattr(RootCauseReporter, "generate", _generate)
    pipeline = FailureAnalysisPipeline(
        PipelineConfig(
            [PipelineStage.ROOT_CAUSE_REASONING, PipelineStage.ROOT_CAUSE_REPORTING],
            failure_policy=failure_policy,
        )
    )

    with pytest.raises(DuplicateHypothesisError, match="duplicate"):
        pipeline.analyze(DESCRIPTION, hypotheses=(first, first))
    assert calls == ["reasoning"]

    for invalid in (123, "not hypotheses", first):
        with pytest.raises(TypeError):
            pipeline.analyze(
                DESCRIPTION,
                hypotheses=invalid,  # type: ignore[arg-type]
            )
    assert calls == ["reasoning"]


def test_invalid_hypotheses_are_ignored_when_reasoning_is_not_selected() -> (
    None
):
    pipeline = FailureAnalysisPipeline(
        PipelineConfig([PipelineStage.RULE_CLASSIFICATION])
    )
    result = pipeline.analyze(DESCRIPTION, hypotheses=123)  # type: ignore[arg-type]
    assert result.completed_stages == (
        PipelineStage.VALIDATION,
        PipelineStage.PREPROCESSING,
        PipelineStage.RULE_CLASSIFICATION,
    )
    assert result.reasoning_result is None


def test_reasoning_validation_errors_follow_failure_policy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    error = InvalidReasoningResultError("internal reasoning result invalid")
    first = _hypotheses(1)[0]
    reporter_calls: list[str] = []

    def _raise_evaluate(
        self: RootCauseReasoner, hypotheses: object
    ) -> object:
        raise error

    original_generate = RootCauseReporter.generate

    def _recording_generate(
        self: RootCauseReporter, reasoning: object
    ) -> object:
        reporter_calls.append("called")
        return original_generate(self, reasoning)  # type: ignore[arg-type]

    monkeypatch.setattr(RootCauseReasoner, "evaluate", _raise_evaluate)
    monkeypatch.setattr(RootCauseReporter, "generate", _recording_generate)
    stages = [
        PipelineStage.ROOT_CAUSE_REASONING,
        PipelineStage.ROOT_CAUSE_REPORTING,
    ]

    recorded = FailureAnalysisPipeline(
        PipelineConfig(stages, failure_policy=FailurePolicy.RECORD)
    ).analyze(DESCRIPTION, hypotheses=(first,))
    reasoning_stage = recorded.stage_for(
        PipelineStage.ROOT_CAUSE_REASONING
    )
    reporting_stage = recorded.stage_for(PipelineStage.ROOT_CAUSE_REPORTING)
    assert reasoning_stage.status is StageStatus.FAILED
    assert reasoning_stage.reason is StageReason.ENGINE_ERROR
    assert reasoning_stage.error_type == "InvalidReasoningResultError"
    assert reasoning_stage.error_message == "internal reasoning result invalid"
    assert reporting_stage.status is StageStatus.SKIPPED
    assert reporting_stage.reason is StageReason.PREREQUISITE_NOT_COMPLETED
    assert recorded.failed_stages == (PipelineStage.ROOT_CAUSE_REASONING,)
    assert recorded.reasoning_result is None
    assert recorded.root_cause_report is None
    assert reporter_calls == []

    with pytest.raises(InvalidReasoningResultError) as exc_info:
        FailureAnalysisPipeline(
            PipelineConfig(stages, failure_policy=FailurePolicy.RAISE)
        ).analyze(DESCRIPTION, hypotheses=(first,))
    assert exc_info.value is error
    assert reporter_calls == []


# ---------------------------------------------------------------------------
# Mixed stage outcomes, short-circuiting, and invalid engine results
# ---------------------------------------------------------------------------


def test_mixed_stage_outcomes_can_be_recorded_and_repeat_deterministically() -> (
    None
):
    rule_error = RuntimeError("rule engine failed")
    anomaly_error = AnomalyPredictionError("anomaly score invalid")

    class _FailingRuleEngine(RuleEngine):
        def evaluate(self, preprocessing_result: object) -> object:
            raise rule_error

    class _DependencyClassifier(MLClassifier):
        @property
        def is_trained(self) -> bool:
            return True

        def predict(self, source: object) -> PredictionResult:
            raise MLDependencyError("optional ML dependencies absent")

    class _FailingDetector(AnomalyDetector):
        @property
        def is_trained(self) -> bool:
            return True

        def predict(self, source: object) -> object:
            raise anomaly_error

    hypotheses = _hypotheses(2)
    config = PipelineConfig(OPTIONAL_STAGES, failure_policy=FailurePolicy.RECORD)
    pipeline = FailureAnalysisPipeline(
        config,
        rule_engine=_FailingRuleEngine(()),
        ml_classifier=_DependencyClassifier(),
        anomaly_detector=_FailingDetector(),
    )
    first = pipeline.analyze(DESCRIPTION, hypotheses=hypotheses)
    second = pipeline.analyze(DESCRIPTION, hypotheses=reversed(hypotheses))

    assert first == second
    assert first is not second
    assert hash(first) == hash(second)
    assert first.completed_stages == (
        PipelineStage.VALIDATION,
        PipelineStage.PREPROCESSING,
        PipelineStage.ROOT_CAUSE_REASONING,
        PipelineStage.ROOT_CAUSE_REPORTING,
    )
    assert first.unavailable_stages == (PipelineStage.ML_CLASSIFICATION,)
    assert first.failed_stages == (
        PipelineStage.RULE_CLASSIFICATION,
        PipelineStage.ANOMALY_DETECTION,
    )
    assert first.skipped_stages == ()
    assert first.has_failures is True
    assert first.classification_result is None
    assert first.ml_prediction is None
    assert first.anomaly_result is None

    rule_stage = first.stage_for(PipelineStage.RULE_CLASSIFICATION)
    assert rule_stage.error_type == "RuntimeError"
    assert rule_stage.error_message == "rule engine failed"
    ml_stage = first.stage_for(PipelineStage.ML_CLASSIFICATION)
    assert ml_stage.reason is StageReason.DEPENDENCY_UNAVAILABLE
    assert "MLDependencyError" in ml_stage.detail
    anomaly_stage = first.stage_for(PipelineStage.ANOMALY_DETECTION)
    assert anomaly_stage.error_type == "AnomalyPredictionError"
    assert anomaly_stage.error_message == "anomaly score invalid"

    expected_report = RootCauseReporter().generate(
        RootCauseReasoner().evaluate(hypotheses)
    )
    assert first.root_cause_report == expected_report
    assert first.root_cause_report is not None
    assert report_to_json(first.root_cause_report) == report_to_json(
        second.root_cause_report
    )


def test_raise_policy_stops_after_first_failure_and_skips_downstream() -> None:
    rule_error = RuntimeError("rule engine failed first")
    calls: list[str] = []
    consumed: list[str] = []

    class _FailingRuleEngine(RuleEngine):
        def evaluate(self, preprocessing_result: object) -> object:
            calls.append("rule")
            raise rule_error

    class _SpyClassifier(MLClassifier):
        @property
        def is_trained(self) -> bool:
            calls.append("ml-readiness")
            return True

        def predict(self, source: object) -> PredictionResult:
            calls.append("ml")
            raise AssertionError("ML must not run after rule failure")

    class _SpyDetector(AnomalyDetector):
        @property
        def is_trained(self) -> bool:
            calls.append("anomaly-readiness")
            return True

        def predict(self, source: object) -> object:
            calls.append("anomaly")
            raise AssertionError("anomaly must not run after rule failure")

    def _hypothesis_stream() -> Iterator[RootCauseHypothesis]:
        consumed.append("started")
        yield _hypotheses(1)[0]

    pipeline = FailureAnalysisPipeline(
        PipelineConfig(OPTIONAL_STAGES, failure_policy=FailurePolicy.RAISE),
        rule_engine=_FailingRuleEngine(()),
        ml_classifier=_SpyClassifier(),
        anomaly_detector=_SpyDetector(),
    )
    with pytest.raises(RuntimeError) as exc_info:
        pipeline.analyze(DESCRIPTION, hypotheses=_hypothesis_stream())

    assert exc_info.value is rule_error
    assert calls == ["rule"]
    assert consumed == []


@pytest.mark.parametrize("failure_policy", list(FailurePolicy))
def test_invalid_native_engine_results_raise_invalid_stage_result(
    failure_policy: FailurePolicy,
) -> None:
    class _WrongRuleEngine(RuleEngine):
        def evaluate(self, preprocessing_result: object) -> object:
            return "not a ClassificationResult"

    class _WrongClassifier(MLClassifier):
        @property
        def is_trained(self) -> bool:
            return True

        def predict(self, source: object) -> object:
            return "not a PredictionResult"

    class _WrongDetector(AnomalyDetector):
        @property
        def is_trained(self) -> bool:
            return True

        def predict(self, source: object) -> object:
            return "not an AnomalyResult"

    config = PipelineConfig(
        [
            PipelineStage.RULE_CLASSIFICATION,
            PipelineStage.ML_CLASSIFICATION,
            PipelineStage.ANOMALY_DETECTION,
        ],
        failure_policy=failure_policy,
    )
    for kwargs, match in (
        ({"rule_engine": _WrongRuleEngine(())}, "ClassificationResult"),
        ({"ml_classifier": _WrongClassifier()}, "PredictionResult"),
        ({"anomaly_detector": _WrongDetector()}, "AnomalyResult"),
    ):
        pipeline = FailureAnalysisPipeline(config, **kwargs)
        with pytest.raises(InvalidStageResultError, match=match):
            pipeline.analyze(DESCRIPTION)


def test_result_rejects_tampered_preprocessing_stage_values() -> None:
    base = FailureAnalysisPipeline().analyze(DESCRIPTION)
    preprocessing_result = base.preprocessing_result

    for tampered in (
        replace(preprocessing_result, normalized_description="tampered"),
        replace(preprocessing_result, tokens=("tampered",)),
        replace(preprocessing_result, keywords=("tampered",)),
    ):
        tampered_stages = tuple(
            replace(stage, value=tampered)
            if stage.stage is PipelineStage.PREPROCESSING
            else stage
            for stage in base.stages
        )
        with pytest.raises(
            InvalidAnalysisResultError,
            match="deterministic preprocessing",
        ):
            FailureAnalysisResult(
                config=base.config,
                stages=tampered_stages,
            )

    assert base.preprocessing_result == preprocess(base.failure_record)


# ---------------------------------------------------------------------------
# Exhaustive stage-selection consistency and bounded stress
# ---------------------------------------------------------------------------


def test_all_valid_stage_selections_follow_canonical_order_and_prerequisites(
    trained_classifier: MLClassifier,
    fitted_anomaly_detector: AnomalyDetector,
) -> None:
    hypotheses = _hypotheses(2)
    expected_record = FailureRecord.from_description(DESCRIPTION)
    expected_preprocessing = preprocess(expected_record)
    expected_reasoning = RootCauseReasoner().evaluate(hypotheses)
    expected_values: dict[PipelineStage, object] = {
        PipelineStage.VALIDATION: expected_record,
        PipelineStage.PREPROCESSING: expected_preprocessing,
        PipelineStage.RULE_CLASSIFICATION: RuleEngine(
            DEFAULT_RULES
        ).evaluate(expected_preprocessing),
        PipelineStage.ML_CLASSIFICATION: trained_classifier.predict(
            expected_record
        ),
        PipelineStage.ANOMALY_DETECTION: fitted_anomaly_detector.predict(
            expected_record
        ),
        PipelineStage.ROOT_CAUSE_REASONING: expected_reasoning,
        PipelineStage.ROOT_CAUSE_REPORTING: RootCauseReporter().generate(
            expected_reasoning
        ),
    }

    selections: list[frozenset[PipelineStage]] = []
    for rule in (False, True):
        for ml in (False, True):
            for anomaly in (False, True):
                for reasoning in (False, True):
                    selected = {
                        stage
                        for stage, enabled in (
                            (PipelineStage.RULE_CLASSIFICATION, rule),
                            (PipelineStage.ML_CLASSIFICATION, ml),
                            (PipelineStage.ANOMALY_DETECTION, anomaly),
                            (PipelineStage.ROOT_CAUSE_REASONING, reasoning),
                        )
                        if enabled
                    }
                    selections.append(frozenset(selected))
                    if reasoning:
                        selections.append(
                            frozenset(
                                selected | {PipelineStage.ROOT_CAUSE_REPORTING}
                            )
                        )

    assert len(selections) == 24
    for selected in selections:
        config = PipelineConfig(selected)
        consumed: list[str] = []

        def _hypothesis_stream() -> Iterator[RootCauseHypothesis]:
            consumed.append("started")
            yield from hypotheses

        result = FailureAnalysisPipeline(
            config,
            ml_classifier=trained_classifier,
            anomaly_detector=fitted_anomaly_detector,
        ).analyze(DESCRIPTION, hypotheses=_hypothesis_stream())

        assert tuple(stage.stage for stage in result.stages) == STAGE_ORDER
        assert result.config is config
        for stage in STAGE_ORDER:
            stage_result = result.stage_for(stage)
            if stage in (
                PipelineStage.VALIDATION,
                PipelineStage.PREPROCESSING,
            ) or stage in selected:
                assert stage_result.status is StageStatus.COMPLETED
                assert stage_result.reason is StageReason.COMPLETED
                assert stage_result.value == expected_values[stage]
            else:
                assert stage_result.status is StageStatus.SKIPPED
                assert stage_result.reason is StageReason.NOT_SELECTED
                assert stage_result.value is None

        assert result.completed_stages == tuple(
            stage
            for stage in STAGE_ORDER
            if stage in (PipelineStage.VALIDATION, PipelineStage.PREPROCESSING)
            or stage in selected
        )
        assert result.failed_stages == ()
        assert result.unavailable_stages == ()
        assert result.has_failures is False
        assert consumed == (
            ["started"]
            if PipelineStage.ROOT_CAUSE_REASONING in selected
            else []
        )


def test_repeated_calls_long_input_many_hypotheses_and_serialization_are_stable(
    trained_classifier: MLClassifier,
    fitted_anomaly_detector: AnomalyDetector,
) -> None:
    body = ("Database connection refused after retry; " * 300)[:10000]
    assert len(body) == 10000
    raw = "  " + body + "\n"
    hypotheses = _hypotheses(60)
    expected_ids = tuple(sorted(h.hypothesis_id for h in hypotheses))

    pipeline = FailureAnalysisPipeline(
        PipelineConfig(OPTIONAL_STAGES),
        ml_classifier=trained_classifier,
        anomaly_detector=fitted_anomaly_detector,
    )
    first = pipeline.analyze(raw, hypotheses=hypotheses)
    assert first.completed_stages == STAGE_ORDER
    assert first.failed_stages == ()
    assert first.failure_record.original_description == raw
    assert first.failure_record.validated_description == body
    assert first.preprocessing_result.validated_description == body
    assert first.classification_result is not None
    assert first.classification_result.original_description == raw
    assert first.ml_prediction is not None
    assert first.ml_prediction.original_description == raw
    assert first.anomaly_result is not None
    assert first.anomaly_result.original_description == raw
    report = first.root_cause_report
    assert report is not None
    assert report.hypothesis_count == 60
    assert report.hypothesis_ids == expected_ids
    payload = report_to_json(report)
    parsed = json.loads(payload)
    assert parsed["summary"]["hypothesis_count"] == 60
    assert parsed["summary"]["conflicting_evidence_count"] == 15
    assert report_from_json(payload) == report

    second = pipeline.analyze(raw, hypotheses=reversed(hypotheses))
    assert second == first
    assert second is not first
    assert hash(second) == hash(first)
    assert second.root_cause_report is not None
    assert report_to_json(second.root_cause_report) == payload

    short_hypotheses = _hypotheses(60)
    previous: FailureAnalysisResult | None = None
    previous_payload: str | None = None
    for _ in range(6):
        current = pipeline.analyze(DESCRIPTION, hypotheses=short_hypotheses)
        assert current.completed_stages == STAGE_ORDER
        assert current.root_cause_report is not None
        current_payload = report_to_json(current.root_cause_report)
        assert report_from_json(current_payload) == current.root_cause_report
        if previous is None:
            previous = current
            previous_payload = current_payload
        else:
            assert current == previous
            assert current is not previous
            assert current_payload == previous_payload

    long_unique = " ".join(
        f"ERR{i:05d} database timeout" for i in range(450)
    )[:10000]
    assert len(long_unique) == 10000
    unique_result = pipeline.analyze(
        long_unique, hypotheses=hypotheses[:1]
    )
    assert unique_result.completed_stages == STAGE_ORDER
    assert unique_result.has_failures is False
    assert unique_result.failure_record.original_description == long_unique
    assert unique_result.root_cause_report is not None
    assert (
        report_from_json(report_to_json(unique_result.root_cause_report))
        == unique_result.root_cause_report
    )


# ---------------------------------------------------------------------------
# Standalone optional-dependency isolation
# ---------------------------------------------------------------------------


def test_standalone_workflows_without_optional_ml_dependencies() -> None:
    package_root = str(Path(fuckkit.__file__).resolve().parent.parent)
    search_paths = [package_root]
    script = (
        "import sys\n"
        "for path in reversed(sys.argv[1:]):\n"
        "    if path not in sys.path:\n"
        "        sys.path.insert(0, path)\n"
        "assert 'sklearn' not in sys.modules\n"
        "assert 'numpy' not in sys.modules\n"
        "assert 'scipy' not in sys.modules\n"
        "import fuckkit\n"
        "from fuckkit import (\n"
        "    AnomalyDependencyError, AnomalyDetector, Evidence, EvidenceRole,\n"
        "    EvidenceType, FailureAnalysisPipeline, FailureCategory,\n"
        "    HypothesisEvidence, MLClassifier, MLDependencyError,\n"
        "    PipelineConfig, PipelineStage, RootCauseHypothesis, StageReason,\n"
        "    StageStatus, TrainingExample, report_from_json, report_to_json,\n"
        ")\n"
        "import fuckkit.anomaly\n"
        "import fuckkit.integration\n"
        "import fuckkit.ml\n"
        "import fuckkit.root_cause\n"
        "assert 'sklearn' not in sys.modules\n"
        "assert 'numpy' not in sys.modules\n"
        "assert 'scipy' not in sys.modules\n"
        "rule_result = FailureAnalysisPipeline().analyze(\n"
        "    'Database connection refused'\n"
        ")\n"
        "assert rule_result.classification_result.category == (\n"
        "    'database_connectivity'\n"
        ")\n"
        "assert rule_result.ml_prediction is None\n"
        "assert rule_result.anomaly_result is None\n"
        "evidence = Evidence(\n"
        "    evidence_id='ev-standalone',\n"
        "    evidence_type=EvidenceType.LOG,\n"
        "    content='Synthetic standalone observation.',\n"
        "    source='standalone-test',\n"
        ")\n"
        "hypothesis = RootCauseHypothesis(\n"
        "    hypothesis_id='hyp-standalone',\n"
        "    description='Synthetic standalone candidate.',\n"
        "    evidence=(\n"
        "        HypothesisEvidence(evidence=evidence, role=EvidenceRole.SUPPORTS),\n"
        "    ),\n"
        ")\n"
        "root_cause_config = PipelineConfig((\n"
        "    PipelineStage.ROOT_CAUSE_REASONING,\n"
        "    PipelineStage.ROOT_CAUSE_REPORTING,\n"
        "))\n"
        "root_cause_result = FailureAnalysisPipeline(root_cause_config).analyze(\n"
        "    'Database connection refused', hypotheses=(hypothesis,)\n"
        ")\n"
        "report = root_cause_result.root_cause_report\n"
        "assert report is not None\n"
        "assert report_from_json(report_to_json(report)) == report\n"
        "unconfigured = FailureAnalysisPipeline(PipelineConfig((\n"
        "    PipelineStage.ML_CLASSIFICATION,\n"
        "    PipelineStage.ANOMALY_DETECTION,\n"
        "))).analyze('Database connection refused')\n"
        "for stage in (\n"
        "    PipelineStage.ML_CLASSIFICATION,\n"
        "    PipelineStage.ANOMALY_DETECTION,\n"
        "):\n"
        "    stage_result = unconfigured.stage_for(stage)\n"
        "    assert stage_result.status is StageStatus.UNAVAILABLE\n"
        "    assert stage_result.reason is StageReason.ENGINE_NOT_CONFIGURED\n"
        "untrained = FailureAnalysisPipeline(\n"
        "    PipelineConfig((\n"
        "        PipelineStage.ML_CLASSIFICATION,\n"
        "        PipelineStage.ANOMALY_DETECTION,\n"
        "    )),\n"
        "    ml_classifier=MLClassifier(),\n"
        "    anomaly_detector=AnomalyDetector(),\n"
        ").analyze('Database connection refused')\n"
        "for stage in (\n"
        "    PipelineStage.ML_CLASSIFICATION,\n"
        "    PipelineStage.ANOMALY_DETECTION,\n"
        "):\n"
        "    stage_result = untrained.stage_for(stage)\n"
        "    assert stage_result.status is StageStatus.UNAVAILABLE\n"
        "    assert stage_result.reason is StageReason.ENGINE_NOT_READY\n"
        "assert untrained.has_failures is False\n"
        "class MissingML(MLClassifier):\n"
        "    @property\n"
        "    def is_trained(self):\n"
        "        return True\n"
        "    def predict(self, source):\n"
        "        raise MLDependencyError('ml dependencies unavailable')\n"
        "class MissingAnomaly(AnomalyDetector):\n"
        "    @property\n"
        "    def is_trained(self):\n"
        "        return True\n"
        "    def predict(self, source):\n"
        "        raise AnomalyDependencyError(\n"
        "            'anomaly dependencies unavailable'\n"
        "        )\n"
        "full_config = PipelineConfig((\n"
        "    PipelineStage.RULE_CLASSIFICATION,\n"
        "    PipelineStage.ML_CLASSIFICATION,\n"
        "    PipelineStage.ANOMALY_DETECTION,\n"
        "    PipelineStage.ROOT_CAUSE_REASONING,\n"
        "    PipelineStage.ROOT_CAUSE_REPORTING,\n"
        "))\n"
        "mixed = FailureAnalysisPipeline(\n"
        "    full_config,\n"
        "    ml_classifier=MissingML(),\n"
        "    anomaly_detector=MissingAnomaly(),\n"
        ").analyze(\n"
        "    'Database connection refused', hypotheses=(hypothesis,)\n"
        ")\n"
        "for stage in (\n"
        "    PipelineStage.ML_CLASSIFICATION,\n"
        "    PipelineStage.ANOMALY_DETECTION,\n"
        "):\n"
        "    stage_result = mixed.stage_for(stage)\n"
        "    assert stage_result.status is StageStatus.UNAVAILABLE\n"
        "    assert stage_result.reason is StageReason.DEPENDENCY_UNAVAILABLE\n"
        "assert mixed.failed_stages == ()\n"
        "assert mixed.has_failures is False\n"
        "assert mixed.completed_stages == (\n"
        "    PipelineStage.VALIDATION,\n"
        "    PipelineStage.PREPROCESSING,\n"
        "    PipelineStage.RULE_CLASSIFICATION,\n"
        "    PipelineStage.ROOT_CAUSE_REASONING,\n"
        "    PipelineStage.ROOT_CAUSE_REPORTING,\n"
        ")\n"
        "assert mixed.root_cause_report is not None\n"
        "assert 'sklearn' not in sys.modules\n"
        "assert 'numpy' not in sys.modules\n"
        "assert 'scipy' not in sys.modules\n"
        "examples = [\n"
        "    TrainingExample.from_description(\n"
        "        'Database connection failed',\n"
        "        FailureCategory.DATABASE_CONNECTIVITY,\n"
        "    ),\n"
        "    TrainingExample.from_description(\n"
        "        'Database connection refused',\n"
        "        FailureCategory.DATABASE_CONNECTIVITY,\n"
        "    ),\n"
        "    TrainingExample.from_description(\n"
        "        'Request timed out',\n"
        "        FailureCategory.TIMEOUT,\n"
        "    ),\n"
        "    TrainingExample.from_description(\n"
        "        'Request deadline exceeded',\n"
        "        FailureCategory.TIMEOUT,\n"
        "    ),\n"
        "]\n"
        "try:\n"
        "    MLClassifier().fit(examples)\n"
        "except MLDependencyError:\n"
        "    pass\n"
        "else:\n"
        "    raise AssertionError('expected MLDependencyError')\n"
        "references = [\n"
        "    'HTTP 503 from gateway while routing request to catalog',\n"
        "    'HTTP 502 from gateway while routing request to orders',\n"
        "    'HTTP 504 from gateway while waiting for inventory',\n"
        "    'HTTP 500 from catalog while loading product page',\n"
        "    'HTTP 404 from gateway while routing unknown endpoint',\n"
        "]\n"
        "try:\n"
        "    AnomalyDetector().fit(references)\n"
        "except AnomalyDependencyError:\n"
        "    pass\n"
        "else:\n"
        "    raise AssertionError('expected AnomalyDependencyError')\n"
        "assert 'sklearn' not in sys.modules\n"
        "assert 'numpy' not in sys.modules\n"
        "assert 'scipy' not in sys.modules\n"
        "print('ok')\n"
    )
    completed = subprocess.run(
        [sys.executable, "-I", "-S", "-c", script, *search_paths],
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    assert completed.stdout.strip() == "ok"
