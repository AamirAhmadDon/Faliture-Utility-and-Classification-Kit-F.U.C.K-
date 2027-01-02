"""Behavioral tests for the Sprint 12 integration pipeline."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import FrozenInstanceError

import pytest

from fuckkit import (
    DEFAULT_RULES,
    OPTIONAL_STAGES,
    REPORT_SCHEMA,
    STAGE_ORDER,
    AnomalyDependencyError,
    AnomalyDetector,
    AnomalyModelConfig,
    AnomalyPredictionError,
    ClassificationStatus,
    DescriptionTooLongError,
    DuplicateHypothesisError,
    EmptyDescriptionError,
    Evidence,
    EvidenceRole,
    EvidenceType,
    FailureAnalysisPipeline,
    FailureCategory,
    FailurePolicy,
    FailureRecord,
    HypothesisEvidence,
    MLClassifier,
    MLDependencyError,
    NonAlphanumericDescriptionError,
    PipelineConfig,
    PipelineStage,
    PredictionError,
    PredictionResult,
    RootCauseHypothesis,
    RootCauseReasoner,
    RootCauseReporter,
    RuleEngine,
    StageReason,
    StageStatus,
    TrainingExample,
    prepare_training_data,
    preprocess,
    report_from_dict,
    report_from_json,
    report_to_dict,
    report_to_json,
)
import fuckkit.anomaly.engine as anomaly_engine

DESCRIPTION = "SQLSTATE[08006] database connection failed to host 10.0.0.5"


def _hypotheses() -> tuple[RootCauseHypothesis, RootCauseHypothesis]:
    log_evidence = Evidence(
        evidence_id="ev-log-1",
        evidence_type=EvidenceType.LOG,
        content="Database connection failed before query execution.",
        source="database.log",
    )
    metric_evidence = Evidence(
        evidence_id="ev-metric-1",
        evidence_type=EvidenceType.METRIC,
        content="Connection pool utilization was elevated.",
        source="metrics-collector",
    )
    first = RootCauseHypothesis(
        hypothesis_id="hyp-1",
        description="Database became unreachable.",
        category="database",
        evidence=(
            HypothesisEvidence(
                evidence=log_evidence, role=EvidenceRole.SUPPORTS
            ),
        ),
    )
    second = RootCauseHypothesis(
        hypothesis_id="hyp-2",
        description="Pool exhaustion reduced available capacity.",
        evidence=(
            HypothesisEvidence(
                evidence=metric_evidence, role=EvidenceRole.CONTEXTUAL
            ),
        ),
    )
    return first, second


@pytest.fixture(scope="module")
def trained_classifier() -> MLClassifier:
    pytest.importorskip("sklearn")
    examples = [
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
    return MLClassifier().fit(prepare_training_data(examples))


@pytest.fixture(scope="module")
def fitted_anomaly_detector() -> AnomalyDetector:
    pytest.importorskip("sklearn")
    references = [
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
    config = AnomalyModelConfig(n_estimators=50, random_state=42)
    return AnomalyDetector(config).fit(references)


# ---------------------------------------------------------------------------
# Pipeline construction and configuration exposure
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "kwargs,match",
    [
        ({"config": {"stages": []}}, "config"),
        ({"config": "rule_classification"}, "config"),
        ({"rule_engine": "rules"}, "rule_engine"),
        ({"ml_classifier": "model"}, "ml_classifier"),
        ({"anomaly_detector": "detector"}, "anomaly_detector"),
    ],
)
def test_pipeline_constructor_rejects_invalid_argument_types(
    kwargs: dict[str, object], match: str
) -> None:
    with pytest.raises(TypeError, match=match):
        FailureAnalysisPipeline(**kwargs)  # type: ignore[arg-type]


def test_pipeline_exposes_immutable_config_and_supplied_engines() -> None:
    config = PipelineConfig([PipelineStage.ML_CLASSIFICATION])
    classifier = MLClassifier()
    detector = AnomalyDetector()
    rule_engine = RuleEngine(DEFAULT_RULES)
    pipeline = FailureAnalysisPipeline(
        config,
        rule_engine=rule_engine,
        ml_classifier=classifier,
        anomaly_detector=detector,
    )
    assert pipeline.config is config
    assert pipeline.rule_engine is rule_engine
    assert pipeline.ml_classifier is classifier
    assert pipeline.anomaly_detector is detector
    with pytest.raises(AttributeError):
        pipeline.config = PipelineConfig()  # type: ignore[misc]


# ---------------------------------------------------------------------------
# Core execution and deterministic default behavior
# ---------------------------------------------------------------------------


def test_default_pipeline_runs_core_and_rule_stages_only() -> None:
    pipeline = FailureAnalysisPipeline()
    assert pipeline.config == PipelineConfig()
    assert isinstance(pipeline.rule_engine, RuleEngine)
    assert pipeline.ml_classifier is None
    assert pipeline.anomaly_detector is None

    source = "  Database connection refused  "
    result = pipeline.analyze(source)

    assert result.config is pipeline.config
    assert tuple(stage.stage for stage in result.stages) == STAGE_ORDER
    record = FailureRecord.from_description(source)
    assert record.original_description == source
    assert record.validated_description == "Database connection refused"
    assert result.failure_record == record
    assert result.preprocessing_result == preprocess(record)
    assert result.preprocessing_result.original_description == source
    assert result.classification_result == RuleEngine(DEFAULT_RULES).evaluate(
        preprocess(record)
    )
    assert result.classification_result is not None
    assert result.classification_result.status is ClassificationStatus.MATCHED
    assert result.classification_result.category == "database_connectivity"
    assert (
        result.classification_result.matched_rule_id
        == "database-connection-refused"
    )
    assert (
        result.classification_result
        is result.stage_for(PipelineStage.RULE_CLASSIFICATION).value
    )
    assert result.failure_record is result.stage_for(
        PipelineStage.VALIDATION
    ).value
    assert result.preprocessing_result is result.stage_for(
        PipelineStage.PREPROCESSING
    ).value

    assert result.completed_stages == (
        PipelineStage.VALIDATION,
        PipelineStage.PREPROCESSING,
        PipelineStage.RULE_CLASSIFICATION,
    )
    assert result.skipped_stages == (
        PipelineStage.ML_CLASSIFICATION,
        PipelineStage.ANOMALY_DETECTION,
        PipelineStage.ROOT_CAUSE_REASONING,
        PipelineStage.ROOT_CAUSE_REPORTING,
    )
    assert result.unavailable_stages == ()
    assert result.failed_stages == ()
    assert result.has_failures is False
    assert result.ml_prediction is None
    assert result.anomaly_result is None
    assert result.reasoning_result is None
    assert result.root_cause_report is None

    for stage in result.skipped_stages:
        stage_result = result.stage_for(stage)
        assert stage_result.status is StageStatus.SKIPPED
        assert stage_result.reason is StageReason.NOT_SELECTED
        assert stage_result.value is None
        assert stage_result.error_type is None
        assert stage_result.error_message is None
        assert stage_result.detail


def test_failure_record_input_is_preserved_without_mutation() -> None:
    source = FailureRecord.from_description("  Database connection refused  ")
    result = FailureAnalysisPipeline().analyze(source)

    assert result.failure_record is source
    assert result.failure_record == source
    assert result.failure_record.original_description == (
        source.original_description
    )
    assert result.failure_record.validated_description == (
        source.validated_description
    )
    assert result.preprocessing_result.original_description == (
        source.original_description
    )
    assert source.validated_description == "Database connection refused"


@pytest.mark.parametrize(
    "source,error_type",
    [
        ("", EmptyDescriptionError),
        ("   ", EmptyDescriptionError),
        ("---", NonAlphanumericDescriptionError),
        ("a" * 10001, DescriptionTooLongError),
        (123, TypeError),
        (None, TypeError),
        (["description"], TypeError),
    ],
)
def test_invalid_sources_raise_existing_validation_errors(
    source: object, error_type: type[Exception]
) -> None:
    pipeline = FailureAnalysisPipeline()
    with pytest.raises(error_type):
        pipeline.analyze(source)  # type: ignore[arg-type]


@pytest.mark.parametrize("failure_policy", list(FailurePolicy))
def test_invalid_sources_propagate_under_every_policy(
    failure_policy: FailurePolicy,
) -> None:
    pipeline = FailureAnalysisPipeline(
        PipelineConfig(all_optional_stages(), failure_policy=failure_policy)
    )
    for source, error_type in (
        ("", EmptyDescriptionError),
        ("---", NonAlphanumericDescriptionError),
        ("a" * 10001, DescriptionTooLongError),
        (123, TypeError),
    ):
        with pytest.raises(error_type):
            pipeline.analyze(source)  # type: ignore[arg-type]


def test_invalid_failure_record_fields_are_revalidated() -> None:
    pipeline = FailureAnalysisPipeline()
    with pytest.raises(TypeError, match="original_description"):
        pipeline.analyze(
            FailureRecord(
                original_description=123,  # type: ignore[arg-type]
                validated_description="valid text",
            )
        )
    with pytest.raises(EmptyDescriptionError):
        pipeline.analyze(
            FailureRecord(
                original_description="raw text",
                validated_description="   ",
            )
        )
    with pytest.raises(NonAlphanumericDescriptionError):
        pipeline.analyze(
            FailureRecord(
                original_description="raw text",
                validated_description="---",
            )
        )


def test_unmatched_description_is_explicit_not_fabricated() -> None:
    description = "qzxjkv wmplf"
    assert (
        RuleEngine(DEFAULT_RULES)
        .evaluate(preprocess(description))
        .status
        is ClassificationStatus.UNMATCHED
    )
    result = FailureAnalysisPipeline().analyze(description)

    classification = result.classification_result
    assert classification is not None
    assert classification.status is ClassificationStatus.UNMATCHED
    assert classification.category is None
    assert classification.matched_rule_id is None
    assert classification.matches == ()
    assert result.ml_prediction is None
    assert result.anomaly_result is None
    assert result.reasoning_result is None
    assert result.root_cause_report is None


def test_empty_configuration_skips_all_optional_stages() -> None:
    result = FailureAnalysisPipeline(PipelineConfig(())).analyze(
        "Database connection refused"
    )
    assert result.completed_stages == (
        PipelineStage.VALIDATION,
        PipelineStage.PREPROCESSING,
    )
    assert result.skipped_stages == (
        PipelineStage.RULE_CLASSIFICATION,
        PipelineStage.ML_CLASSIFICATION,
        PipelineStage.ANOMALY_DETECTION,
        PipelineStage.ROOT_CAUSE_REASONING,
        PipelineStage.ROOT_CAUSE_REPORTING,
    )
    assert all(
        stage.reason is StageReason.NOT_SELECTED
        for stage in result.stages
        if stage.status is StageStatus.SKIPPED
    )
    assert result.classification_result is None


# ---------------------------------------------------------------------------
# Optional stage availability and explicit prerequisite skips
# ---------------------------------------------------------------------------


def all_optional_stages() -> frozenset[PipelineStage]:
    return frozenset(OPTIONAL_STAGES)


@pytest.mark.parametrize("failure_policy", list(FailurePolicy))
def test_missing_optional_engines_are_unavailable(
    failure_policy: FailurePolicy,
) -> None:
    config = PipelineConfig(
        [PipelineStage.ML_CLASSIFICATION, PipelineStage.ANOMALY_DETECTION],
        failure_policy=failure_policy,
    )
    result = FailureAnalysisPipeline(config).analyze(DESCRIPTION)

    assert result.stage_for(PipelineStage.RULE_CLASSIFICATION).status is (
        StageStatus.SKIPPED
    )
    for stage in (
        PipelineStage.ML_CLASSIFICATION,
        PipelineStage.ANOMALY_DETECTION,
    ):
        stage_result = result.stage_for(stage)
        assert stage_result.status is StageStatus.UNAVAILABLE
        assert stage_result.reason is StageReason.ENGINE_NOT_CONFIGURED
        assert stage_result.value is None
        assert stage_result.error_type is None
        assert "No " in stage_result.detail
    assert result.unavailable_stages == (
        PipelineStage.ML_CLASSIFICATION,
        PipelineStage.ANOMALY_DETECTION,
    )
    assert result.skipped_stages == (
        PipelineStage.RULE_CLASSIFICATION,
        PipelineStage.ROOT_CAUSE_REASONING,
        PipelineStage.ROOT_CAUSE_REPORTING,
    )
    assert result.failed_stages == ()
    assert result.has_failures is False
    assert result.ml_prediction is None
    assert result.anomaly_result is None


@pytest.mark.parametrize("failure_policy", list(FailurePolicy))
def test_untrained_supplied_engines_are_unavailable_and_not_trained(
    failure_policy: FailurePolicy,
) -> None:
    classifier = MLClassifier()
    detector = AnomalyDetector()
    config = PipelineConfig(
        [
            PipelineStage.RULE_CLASSIFICATION,
            PipelineStage.ML_CLASSIFICATION,
            PipelineStage.ANOMALY_DETECTION,
        ],
        failure_policy=failure_policy,
    )
    pipeline = FailureAnalysisPipeline(
        config,
        ml_classifier=classifier,
        anomaly_detector=detector,
    )
    result = pipeline.analyze(DESCRIPTION)

    assert result.stage_for(PipelineStage.RULE_CLASSIFICATION).status is (
        StageStatus.COMPLETED
    )
    ml_stage = result.stage_for(PipelineStage.ML_CLASSIFICATION)
    anomaly_stage = result.stage_for(PipelineStage.ANOMALY_DETECTION)
    assert ml_stage.status is StageStatus.UNAVAILABLE
    assert ml_stage.reason is StageReason.ENGINE_NOT_READY
    assert anomaly_stage.status is StageStatus.UNAVAILABLE
    assert anomaly_stage.reason is StageReason.ENGINE_NOT_READY
    assert "not trained" in ml_stage.detail
    assert "not fitted" in anomaly_stage.detail
    assert result.ml_prediction is None
    assert result.anomaly_result is None
    assert classifier.is_trained is False
    assert classifier.pipeline is None
    assert detector.is_trained is False
    assert detector.reference_size is None


class _DependencyMissingClassifier(MLClassifier):
    @property
    def is_trained(self) -> bool:
        return True

    def predict(self, source: object) -> PredictionResult:
        raise MLDependencyError("simulated missing scikit-learn")


class _DependencyMissingDetector(AnomalyDetector):
    @property
    def is_trained(self) -> bool:
        return True

    def predict(self, source: object) -> object:
        raise AnomalyDependencyError("simulated missing anomaly dependency")


@pytest.mark.parametrize("failure_policy", list(FailurePolicy))
def test_optional_dependency_errors_are_unavailable_not_failures(
    failure_policy: FailurePolicy,
) -> None:
    first, second = _hypotheses()
    config = PipelineConfig(
        all_optional_stages(), failure_policy=failure_policy
    )
    pipeline = FailureAnalysisPipeline(
        config,
        ml_classifier=_DependencyMissingClassifier(),
        anomaly_detector=_DependencyMissingDetector(),
    )
    result = pipeline.analyze(DESCRIPTION, hypotheses=(first, second))

    for stage in (
        PipelineStage.ML_CLASSIFICATION,
        PipelineStage.ANOMALY_DETECTION,
    ):
        stage_result = result.stage_for(stage)
        assert stage_result.status is StageStatus.UNAVAILABLE
        assert stage_result.reason is StageReason.DEPENDENCY_UNAVAILABLE
        assert stage_result.value is None
        assert stage_result.error_type is None
        assert "simulated missing" in stage_result.detail
    assert result.failed_stages == ()
    assert result.has_failures is False
    assert result.unavailable_stages == (
        PipelineStage.ML_CLASSIFICATION,
        PipelineStage.ANOMALY_DETECTION,
    )
    assert result.classification_result is not None
    assert result.reasoning_result is not None
    assert result.root_cause_report is not None


def test_real_anomaly_engine_dependency_error_is_unavailable(
    fitted_anomaly_detector: AnomalyDetector,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _missing_dependencies() -> object:
        raise AnomalyDependencyError("simulated missing anomaly dependency")

    monkeypatch.setattr(
        anomaly_engine,
        "require_anomaly_dependencies",
        _missing_dependencies,
    )
    pipeline = FailureAnalysisPipeline(
        PipelineConfig([PipelineStage.ANOMALY_DETECTION]),
        anomaly_detector=fitted_anomaly_detector,
    )
    result = pipeline.analyze(DESCRIPTION)
    stage_result = result.stage_for(PipelineStage.ANOMALY_DETECTION)
    assert stage_result.status is StageStatus.UNAVAILABLE
    assert stage_result.reason is StageReason.DEPENDENCY_UNAVAILABLE
    assert stage_result.value is None
    assert "AnomalyDependencyError" in stage_result.detail
    assert result.anomaly_result is None
    assert result.has_failures is False


@pytest.mark.parametrize("failure_policy", list(FailurePolicy))
def test_no_hypotheses_skips_reasoning_and_reporting_prerequisite(
    failure_policy: FailurePolicy,
) -> None:
    config = PipelineConfig(
        [
            PipelineStage.ROOT_CAUSE_REASONING,
            PipelineStage.ROOT_CAUSE_REPORTING,
        ],
        failure_policy=failure_policy,
    )
    result = FailureAnalysisPipeline(config).analyze(DESCRIPTION)

    reasoning = result.stage_for(PipelineStage.ROOT_CAUSE_REASONING)
    reporting = result.stage_for(PipelineStage.ROOT_CAUSE_REPORTING)
    assert reasoning.status is StageStatus.SKIPPED
    assert reasoning.reason is StageReason.NO_HYPOTHESES
    assert reasoning.value is None
    assert "No root-cause hypotheses" in reasoning.detail
    assert reporting.status is StageStatus.SKIPPED
    assert reporting.reason is StageReason.PREREQUISITE_NOT_COMPLETED
    assert reporting.value is None
    assert "requires completed root-cause reasoning" in reporting.detail
    assert result.reasoning_result is None
    assert result.root_cause_report is None
    assert result.skipped_stages == (
        PipelineStage.RULE_CLASSIFICATION,
        PipelineStage.ML_CLASSIFICATION,
        PipelineStage.ANOMALY_DETECTION,
        PipelineStage.ROOT_CAUSE_REASONING,
        PipelineStage.ROOT_CAUSE_REPORTING,
    )
    assert result.failed_stages == ()
    assert result.has_failures is False


@pytest.mark.parametrize("failure_policy", list(FailurePolicy))
def test_partial_completion_without_optional_engines(
    failure_policy: FailurePolicy,
) -> None:
    first, second = _hypotheses()
    config = PipelineConfig(
        all_optional_stages(), failure_policy=failure_policy
    )
    result = FailureAnalysisPipeline(config).analyze(
        DESCRIPTION, hypotheses=(second, first)
    )

    assert result.completed_stages == (
        PipelineStage.VALIDATION,
        PipelineStage.PREPROCESSING,
        PipelineStage.RULE_CLASSIFICATION,
        PipelineStage.ROOT_CAUSE_REASONING,
        PipelineStage.ROOT_CAUSE_REPORTING,
    )
    assert result.unavailable_stages == (
        PipelineStage.ML_CLASSIFICATION,
        PipelineStage.ANOMALY_DETECTION,
    )
    assert result.skipped_stages == ()
    assert result.failed_stages == ()
    assert result.has_failures is False
    assert result.ml_prediction is None
    assert result.anomaly_result is None
    assert result.classification_result is not None
    assert result.reasoning_result is not None
    assert result.root_cause_report is not None
    assert (
        result.root_cause_report
        == RootCauseReporter().generate(
            RootCauseReasoner().evaluate((first, second))
        )
    )


# ---------------------------------------------------------------------------
# Full end-to-end execution and serialization
# ---------------------------------------------------------------------------


def test_full_pipeline_preserves_native_outputs_and_serializes_report(
    trained_classifier: MLClassifier,
    fitted_anomaly_detector: AnomalyDetector,
) -> None:
    first, second = _hypotheses()
    config = PipelineConfig(all_optional_stages())
    pipeline = FailureAnalysisPipeline(
        config,
        ml_classifier=trained_classifier,
        anomaly_detector=fitted_anomaly_detector,
    )
    result = pipeline.analyze(DESCRIPTION, hypotheses=(second, first))

    record = FailureRecord.from_description(DESCRIPTION)
    expected_preprocessing = preprocess(record)
    expected_classification = RuleEngine(DEFAULT_RULES).evaluate(
        expected_preprocessing
    )
    expected_prediction = trained_classifier.predict(record)
    expected_anomaly = fitted_anomaly_detector.predict(record)
    expected_reasoning = RootCauseReasoner().evaluate((second, first))
    expected_report = RootCauseReporter().generate(expected_reasoning)

    assert result.completed_stages == STAGE_ORDER
    assert result.skipped_stages == ()
    assert result.unavailable_stages == ()
    assert result.failed_stages == ()
    assert result.has_failures is False
    assert result.failure_record == record
    assert result.preprocessing_result == expected_preprocessing
    assert result.classification_result == expected_classification
    assert result.classification_result is not None
    assert (
        result.classification_result.status
        is ClassificationStatus.MATCHED
    )
    assert result.classification_result.category == "database_connectivity"
    assert result.ml_prediction == expected_prediction
    assert result.ml_prediction is result.stage_for(
        PipelineStage.ML_CLASSIFICATION
    ).value
    assert result.anomaly_result == expected_anomaly
    assert result.anomaly_result is result.stage_for(
        PipelineStage.ANOMALY_DETECTION
    ).value
    assert result.reasoning_result == expected_reasoning
    assert result.reasoning_result is result.stage_for(
        PipelineStage.ROOT_CAUSE_REASONING
    ).value
    assert result.root_cause_report == expected_report
    assert result.root_cause_report is result.stage_for(
        PipelineStage.ROOT_CAUSE_REPORTING
    ).value

    report = result.root_cause_report
    assert report is not None
    assert report.hypothesis_ids == ("hyp-1", "hyp-2")
    assert {trace.evidence_id for trace in report.evidence_traces} == {
        "ev-log-1",
        "ev-metric-1",
    }
    assert all(
        trace.evidence
        in (
            first.evidence[0].evidence,
            second.evidence[0].evidence,
        )
        for trace in report.evidence_traces
    )

    data = report_to_dict(report)
    assert data["schema"] == REPORT_SCHEMA
    assert report_from_dict(data) == expected_report
    payload = report_to_json(report)
    assert payload == report_to_json(expected_report)
    assert report_from_json(payload) == expected_report
    assert report_to_dict(result.root_cause_report) == data


def test_pipeline_runs_are_deterministic_and_results_are_immutable(
    trained_classifier: MLClassifier,
    fitted_anomaly_detector: AnomalyDetector,
) -> None:
    first, second = _hypotheses()
    pipeline = FailureAnalysisPipeline(
        PipelineConfig(all_optional_stages()),
        ml_classifier=trained_classifier,
        anomaly_detector=fitted_anomaly_detector,
    )

    first_run = pipeline.analyze(DESCRIPTION, hypotheses=(first, second))
    second_run = pipeline.analyze(DESCRIPTION, hypotheses=(second, first))

    assert first_run == second_run
    assert first_run is not second_run
    assert hash(first_run) == hash(second_run)
    assert first_run.root_cause_report is not None
    assert second_run.root_cause_report is not None
    assert report_to_dict(first_run.root_cause_report) == report_to_dict(
        second_run.root_cause_report
    )
    assert report_to_json(first_run.root_cause_report) == report_to_json(
        second_run.root_cause_report
    )
    assert isinstance(first_run.stages, tuple)
    assert isinstance(first_run.config.stages, frozenset)

    with pytest.raises(FrozenInstanceError):
        first_run.config = PipelineConfig(())  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        first_run.stages = ()  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        first_run.stages[0].status = StageStatus.SKIPPED  # type: ignore[misc]


# ---------------------------------------------------------------------------
# Engine independence and failure policies
# ---------------------------------------------------------------------------


def test_unselected_engines_are_not_invoked_and_hypotheses_not_consumed() -> None:
    calls: list[str] = []
    consumed: list[str] = []

    class _SpyRuleEngine(RuleEngine):
        def evaluate(self, preprocessing_result: object) -> object:
            calls.append("rule")
            raise AssertionError("rule engine must not be invoked")

    class _SpyClassifier(MLClassifier):
        @property
        def is_trained(self) -> bool:
            return True

        def predict(self, source: object) -> PredictionResult:
            calls.append("ml")
            raise AssertionError("ML classifier must not be invoked")

    class _SpyDetector(AnomalyDetector):
        @property
        def is_trained(self) -> bool:
            return True

        def predict(self, source: object) -> object:
            calls.append("anomaly")
            raise AssertionError("anomaly detector must not be invoked")

    first, _ = _hypotheses()

    def _hypotheses_generator() -> Iterable[RootCauseHypothesis]:
        consumed.append("started")
        yield first

    pipeline = FailureAnalysisPipeline(
        PipelineConfig(()),
        rule_engine=_SpyRuleEngine(()),
        ml_classifier=_SpyClassifier(),
        anomaly_detector=_SpyDetector(),
    )
    result = pipeline.analyze(
        DESCRIPTION, hypotheses=_hypotheses_generator()
    )
    assert result.completed_stages == (
        PipelineStage.VALIDATION,
        PipelineStage.PREPROCESSING,
    )
    assert result.classification_result is None
    assert result.ml_prediction is None
    assert result.anomaly_result is None
    assert result.reasoning_result is None
    assert result.root_cause_report is None
    assert calls == []
    assert consumed == []

    reasoning_pipeline = FailureAnalysisPipeline(
        PipelineConfig([PipelineStage.ROOT_CAUSE_REASONING]),
        rule_engine=_SpyRuleEngine(()),
        ml_classifier=_SpyClassifier(),
        anomaly_detector=_SpyDetector(),
    )
    reasoning_result = reasoning_pipeline.analyze(
        DESCRIPTION, hypotheses=_hypotheses_generator()
    )
    assert reasoning_result.reasoning_result is not None
    assert calls == []
    assert consumed == ["started"]


@pytest.mark.parametrize("failure_policy", list(FailurePolicy))
def test_invalid_hypothesis_inputs_propagate_unchanged(
    failure_policy: FailurePolicy,
) -> None:
    first, _ = _hypotheses()
    pipeline = FailureAnalysisPipeline(
        PipelineConfig(
            [PipelineStage.ROOT_CAUSE_REASONING],
            failure_policy=failure_policy,
        )
    )

    with pytest.raises(TypeError):
        pipeline.analyze(DESCRIPTION, hypotheses=first)
    with pytest.raises(TypeError):
        pipeline.analyze(DESCRIPTION, hypotheses=123)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        pipeline.analyze(
            DESCRIPTION,
            hypotheses=("not-a-hypothesis",),  # type: ignore[arg-type]
        )
    with pytest.raises(DuplicateHypothesisError):
        pipeline.analyze(DESCRIPTION, hypotheses=(first, first))


def test_rule_failure_is_recorded_while_independent_stages_complete(
    trained_classifier: MLClassifier,
    fitted_anomaly_detector: AnomalyDetector,
) -> None:
    first, second = _hypotheses()
    error = RuntimeError("rule engine exploded")

    class _FailingRuleEngine(RuleEngine):
        def evaluate(self, preprocessing_result: object) -> object:
            raise error

    pipeline = FailureAnalysisPipeline(
        PipelineConfig(all_optional_stages()),
        rule_engine=_FailingRuleEngine(()),
        ml_classifier=trained_classifier,
        anomaly_detector=fitted_anomaly_detector,
    )
    result = pipeline.analyze(DESCRIPTION, hypotheses=(first, second))

    rule_stage = result.stage_for(PipelineStage.RULE_CLASSIFICATION)
    assert rule_stage.status is StageStatus.FAILED
    assert rule_stage.reason is StageReason.ENGINE_ERROR
    assert rule_stage.value is None
    assert rule_stage.error_type == "RuntimeError"
    assert rule_stage.error_message == "rule engine exploded"
    assert "RuntimeError: rule engine exploded" in rule_stage.detail
    assert result.classification_result is None
    assert result.failed_stages == (PipelineStage.RULE_CLASSIFICATION,)
    assert result.has_failures is True
    assert result.ml_prediction is not None
    assert result.anomaly_result is not None
    assert result.reasoning_result is not None
    assert result.root_cause_report is not None
    assert result.completed_stages == (
        PipelineStage.VALIDATION,
        PipelineStage.PREPROCESSING,
        PipelineStage.ML_CLASSIFICATION,
        PipelineStage.ANOMALY_DETECTION,
        PipelineStage.ROOT_CAUSE_REASONING,
        PipelineStage.ROOT_CAUSE_REPORTING,
    )


def test_ml_and_anomaly_failures_are_recorded_with_engine_error_types() -> None:
    first, _ = _hypotheses()
    ml_error = PredictionError("simulated inconsistent probabilities")
    anomaly_error = AnomalyPredictionError("simulated non-finite score")

    class _FailingClassifier(MLClassifier):
        @property
        def is_trained(self) -> bool:
            return True

        def predict(self, source: object) -> PredictionResult:
            raise ml_error

    class _FailingDetector(AnomalyDetector):
        @property
        def is_trained(self) -> bool:
            return True

        def predict(self, source: object) -> object:
            raise anomaly_error

    pipeline = FailureAnalysisPipeline(
        PipelineConfig(all_optional_stages()),
        ml_classifier=_FailingClassifier(),
        anomaly_detector=_FailingDetector(),
    )
    result = pipeline.analyze(DESCRIPTION, hypotheses=(first,))

    ml_stage = result.stage_for(PipelineStage.ML_CLASSIFICATION)
    anomaly_stage = result.stage_for(PipelineStage.ANOMALY_DETECTION)
    assert ml_stage.status is StageStatus.FAILED
    assert ml_stage.reason is StageReason.ENGINE_ERROR
    assert ml_stage.error_type == "PredictionError"
    assert ml_stage.error_message == "simulated inconsistent probabilities"
    assert anomaly_stage.status is StageStatus.FAILED
    assert anomaly_stage.reason is StageReason.ENGINE_ERROR
    assert anomaly_stage.error_type == "AnomalyPredictionError"
    assert anomaly_stage.error_message == "simulated non-finite score"
    assert result.failed_stages == (
        PipelineStage.ML_CLASSIFICATION,
        PipelineStage.ANOMALY_DETECTION,
    )
    assert result.has_failures is True
    assert result.ml_prediction is None
    assert result.anomaly_result is None
    assert result.classification_result is not None
    assert result.reasoning_result is not None
    assert result.root_cause_report is not None


def test_reporting_failure_is_recorded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    first, _ = _hypotheses()
    error = RuntimeError("reporter exploded")

    def _raise_generate(
        self: RootCauseReporter, reasoning_result: object
    ) -> object:
        raise error

    monkeypatch.setattr(RootCauseReporter, "generate", _raise_generate)
    pipeline = FailureAnalysisPipeline(
        PipelineConfig(
            [
                PipelineStage.ROOT_CAUSE_REASONING,
                PipelineStage.ROOT_CAUSE_REPORTING,
            ]
        )
    )
    result = pipeline.analyze(DESCRIPTION, hypotheses=(first,))

    reporting_stage = result.stage_for(PipelineStage.ROOT_CAUSE_REPORTING)
    assert reporting_stage.status is StageStatus.FAILED
    assert reporting_stage.reason is StageReason.ENGINE_ERROR
    assert reporting_stage.error_type == "RuntimeError"
    assert reporting_stage.error_message == "reporter exploded"
    assert reporting_stage.value is None
    assert result.root_cause_report is None
    assert result.reasoning_result is not None
    assert result.failed_stages == (PipelineStage.ROOT_CAUSE_REPORTING,)
    assert result.has_failures is True


def test_reasoning_failure_skips_reporting_prerequisite(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    first, _ = _hypotheses()
    error = RuntimeError("reasoner exploded")

    def _raise_evaluate(
        self: RootCauseReasoner,
        hypotheses: Iterable[RootCauseHypothesis],
    ) -> object:
        raise error

    monkeypatch.setattr(RootCauseReasoner, "evaluate", _raise_evaluate)
    pipeline = FailureAnalysisPipeline(
        PipelineConfig(
            [
                PipelineStage.ROOT_CAUSE_REASONING,
                PipelineStage.ROOT_CAUSE_REPORTING,
            ]
        )
    )
    result = pipeline.analyze(DESCRIPTION, hypotheses=(first,))

    reasoning_stage = result.stage_for(PipelineStage.ROOT_CAUSE_REASONING)
    reporting_stage = result.stage_for(PipelineStage.ROOT_CAUSE_REPORTING)
    assert reasoning_stage.status is StageStatus.FAILED
    assert reasoning_stage.reason is StageReason.ENGINE_ERROR
    assert reasoning_stage.error_type == "RuntimeError"
    assert reporting_stage.status is StageStatus.SKIPPED
    assert reporting_stage.reason is StageReason.PREREQUISITE_NOT_COMPLETED
    assert reporting_stage.value is None
    assert result.reasoning_result is None
    assert result.root_cause_report is None
    assert result.failed_stages == (PipelineStage.ROOT_CAUSE_REASONING,)
    assert result.has_failures is True


def test_raise_policy_reraises_original_rule_and_optional_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    first, _ = _hypotheses()
    rule_error = RuntimeError("rule failure")
    ml_error = PredictionError("ml failure")
    anomaly_error = AnomalyPredictionError("anomaly failure")
    report_error = RuntimeError("report failure")

    class _FailingRuleEngine(RuleEngine):
        def evaluate(self, preprocessing_result: object) -> object:
            raise rule_error

    class _FailingClassifier(MLClassifier):
        @property
        def is_trained(self) -> bool:
            return True

        def predict(self, source: object) -> PredictionResult:
            raise ml_error

    class _FailingDetector(AnomalyDetector):
        @property
        def is_trained(self) -> bool:
            return True

        def predict(self, source: object) -> object:
            raise anomaly_error

    raise_config = PipelineConfig(
        all_optional_stages(), failure_policy=FailurePolicy.RAISE
    )
    rule_pipeline = FailureAnalysisPipeline(
        raise_config, rule_engine=_FailingRuleEngine(())
    )
    with pytest.raises(RuntimeError) as rule_exc:
        rule_pipeline.analyze(DESCRIPTION, hypotheses=(first,))
    assert rule_exc.value is rule_error

    ml_pipeline = FailureAnalysisPipeline(
        raise_config, ml_classifier=_FailingClassifier()
    )
    with pytest.raises(PredictionError) as ml_exc:
        ml_pipeline.analyze(DESCRIPTION, hypotheses=(first,))
    assert ml_exc.value is ml_error

    anomaly_pipeline = FailureAnalysisPipeline(
        raise_config, anomaly_detector=_FailingDetector()
    )
    with pytest.raises(AnomalyPredictionError) as anomaly_exc:
        anomaly_pipeline.analyze(DESCRIPTION, hypotheses=(first,))
    assert anomaly_exc.value is anomaly_error

    reasoning_error = RuntimeError("reasoning failure")

    def _raise_evaluate(
        self: RootCauseReasoner,
        hypotheses: Iterable[RootCauseHypothesis],
    ) -> object:
        raise reasoning_error

    with monkeypatch.context() as patch:
        patch.setattr(RootCauseReasoner, "evaluate", _raise_evaluate)
        reasoning_pipeline = FailureAnalysisPipeline(raise_config)
        with pytest.raises(RuntimeError) as reasoning_exc:
            reasoning_pipeline.analyze(DESCRIPTION, hypotheses=(first,))
        assert reasoning_exc.value is reasoning_error

    def _raise_generate(
        self: RootCauseReporter, reasoning_result: object
    ) -> object:
        raise report_error

    monkeypatch.setattr(RootCauseReporter, "generate", _raise_generate)
    reporting_pipeline = FailureAnalysisPipeline(raise_config)
    with pytest.raises(RuntimeError) as report_exc:
        reporting_pipeline.analyze(DESCRIPTION, hypotheses=(first,))
    assert report_exc.value is report_error


def test_failure_policy_does_not_wrap_unavailable_engines() -> None:
    result = FailureAnalysisPipeline(
        PipelineConfig(
            [PipelineStage.ML_CLASSIFICATION],
            failure_policy=FailurePolicy.RAISE,
        )
    ).analyze(DESCRIPTION)
    stage_result = result.stage_for(PipelineStage.ML_CLASSIFICATION)
    assert stage_result.status is StageStatus.UNAVAILABLE
    assert stage_result.reason is StageReason.ENGINE_NOT_CONFIGURED
    assert result.has_failures is False


def test_reasoning_generator_error_propagates_under_every_policy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    first, _ = _hypotheses()
    error = RuntimeError("hypothesis source failed")

    def _broken_hypotheses() -> Iterable[RootCauseHypothesis]:
        yield first
        raise error

    for failure_policy in FailurePolicy:
        pipeline = FailureAnalysisPipeline(
            PipelineConfig(
                [PipelineStage.ROOT_CAUSE_REASONING],
                failure_policy=failure_policy,
            )
        )
        with pytest.raises(RuntimeError) as exc_info:
            pipeline.analyze(
                DESCRIPTION, hypotheses=_broken_hypotheses()
            )
        assert exc_info.value is error
