"""Sprint 13 end-to-end workflow and cross-engine contract tests."""

from __future__ import annotations

import copy

import pytest

from fuckkit import (
    DEFAULT_RULES,
    OPTIONAL_STAGES,
    STAGE_ORDER,
    AnomalyDetector,
    AnomalyFeatureError,
    AnomalyModelConfig,
    AnomalyResult,
    ClassificationResult,
    ClassificationStatus,
    Evidence,
    EvidenceRole,
    EvidenceType,
    FailureAnalysisPipeline,
    FailureCategory,
    FailurePolicy,
    FailureRecord,
    HypothesisEvidence,
    HypothesisStatus,
    MLClassifier,
    PipelineConfig,
    PipelineStage,
    PredictionResult,
    RankingStatus,
    ReasoningResult,
    ReasoningStatus,
    ReportSerializationError,
    RootCauseHypothesis,
    RootCauseReasoner,
    RootCauseReporter,
    RootCauseReport,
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
    validate_description,
)

DESCRIPTION = "SQLSTATE[08006] database connection failed to host 10.0.0.5"
RAW_DESCRIPTION = "  SQLSTATE[08006] database connection failed to host 10.0.0.5  \n"


def _all_optional_stages() -> frozenset[PipelineStage]:
    return frozenset(OPTIONAL_STAGES)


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


def _evidence(
    evidence_id: str,
    evidence_type: EvidenceType = EvidenceType.LOG,
) -> Evidence:
    return Evidence(
        evidence_id=evidence_id,
        evidence_type=evidence_type,
        content=f"Observed test condition for {evidence_id}.",
        source="sprint13-workflow-test",
    )


def _workflow_hypotheses() -> list[RootCauseHypothesis]:
    support_a = _evidence("ev-support-a")
    support_b = _evidence("ev-support-b", EvidenceType.METRIC)
    conflict_support = _evidence("ev-conflict-support")
    conflict_against = _evidence("ev-conflict-against", EvidenceType.TRACE)
    return [
        RootCauseHypothesis(
            hypothesis_id="hyp-none",
            description="No evidence was supplied for this candidate.",
        ),
        RootCauseHypothesis(
            hypothesis_id="hyp-conflict",
            description="Supporting and contradicting evidence conflict.",
            category="database",
            evidence=(
                HypothesisEvidence(
                    evidence=conflict_support,
                    role=EvidenceRole.SUPPORTS,
                ),
                HypothesisEvidence(
                    evidence=conflict_against,
                    role=EvidenceRole.CONTRADICTS,
                ),
            ),
        ),
        RootCauseHypothesis(
            hypothesis_id="hyp-b-support",
            description="Candidate supported by metric evidence.",
            evidence=(
                HypothesisEvidence(
                    evidence=support_b, role=EvidenceRole.SUPPORTS
                ),
            ),
        ),
        RootCauseHypothesis(
            hypothesis_id="hyp-context",
            description="Candidate with reused contextual evidence only.",
            evidence=(
                HypothesisEvidence(
                    evidence=support_a, role=EvidenceRole.CONTEXTUAL
                ),
            ),
        ),
        RootCauseHypothesis(
            hypothesis_id="hyp-a-support",
            description="Candidate supported by log evidence.",
            status=HypothesisStatus.SUPPORTED,
            evidence=(
                HypothesisEvidence(
                    evidence=support_a, role=EvidenceRole.SUPPORTS
                ),
            ),
        ),
    ]


def test_workflow_a_rule_only_preserves_native_contracts() -> None:
    raw = "  Database connection refused\t after retry  "
    expected_record = FailureRecord.from_description(raw)
    expected_preprocessing = preprocess(expected_record)
    expected_classification = RuleEngine(DEFAULT_RULES).evaluate(
        expected_preprocessing
    )

    class _RecordingRuleEngine(RuleEngine):
        def __init__(self, rules: object) -> None:
            super().__init__(rules)  # type: ignore[arg-type]
            self.calls: list[tuple[object, object]] = []

        def evaluate(self, preprocessing_result: object) -> object:
            result = super().evaluate(
                preprocessing_result  # type: ignore[arg-type]
            )
            self.calls.append((preprocessing_result, result))
            return result

    engine = _RecordingRuleEngine(DEFAULT_RULES)
    rules_before = engine.rules
    pipeline = FailureAnalysisPipeline(rule_engine=engine)
    result = pipeline.analyze(raw)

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

    record = result.failure_record
    preprocessing = result.preprocessing_result
    classification = result.classification_result
    assert type(record) is FailureRecord
    assert type(preprocessing) is type(expected_preprocessing)
    assert classification is not None
    assert type(classification) is ClassificationResult
    assert record is result.stage_for(PipelineStage.VALIDATION).value
    assert preprocessing is result.stage_for(
        PipelineStage.PREPROCESSING
    ).value
    assert classification is result.stage_for(
        PipelineStage.RULE_CLASSIFICATION
    ).value

    assert record == expected_record
    assert preprocessing == expected_preprocessing
    assert classification == expected_classification
    assert record.original_description == raw
    assert record.validated_description == raw.strip()
    assert preprocessing.original_description == raw
    assert preprocessing.validated_description == raw.strip()
    assert preprocessing.normalized_description == (
        "Database connection refused after retry"
    )
    assert classification.original_description == raw
    assert classification.status is ClassificationStatus.MATCHED
    assert classification.category == "database_connectivity"
    assert classification.matched_rule_id == "database-connection-refused"

    assert len(engine.calls) == 1
    received_preprocessing, returned_classification = engine.calls[0]
    assert received_preprocessing is preprocessing
    assert returned_classification is classification
    assert pipeline.rule_engine is engine
    assert pipeline.config is result.config
    assert engine.rules is rules_before
    assert result.ml_prediction is None
    assert result.anomaly_result is None
    assert result.reasoning_result is None
    assert result.root_cause_report is None


def test_workflow_b_trained_ml_only_preserves_provenance_and_engine_state(
    trained_classifier: MLClassifier,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[MLClassifier, object, PredictionResult]] = []
    original_predict = MLClassifier.predict

    def _recording_predict(
        self: MLClassifier, source: object
    ) -> PredictionResult:
        prediction = original_predict(self, source)  # type: ignore[arg-type]
        calls.append((self, source, prediction))
        return prediction

    def _forbidden(*args: object, **kwargs: object) -> object:
        raise AssertionError("pipeline must not train, save, or load models")

    monkeypatch.setattr(MLClassifier, "predict", _recording_predict)
    monkeypatch.setattr(MLClassifier, "fit", _forbidden)
    monkeypatch.setattr(MLClassifier, "fit_and_evaluate", _forbidden)
    monkeypatch.setattr(MLClassifier, "save", _forbidden)
    monkeypatch.setattr(MLClassifier, "load", _forbidden)

    class _NeverRuleEngine(RuleEngine):
        def evaluate(self, preprocessing_result: object) -> object:
            raise AssertionError("unselected rule engine must not run")

    rule_engine = _NeverRuleEngine(())
    pipeline = FailureAnalysisPipeline(
        PipelineConfig([PipelineStage.ML_CLASSIFICATION]),
        rule_engine=rule_engine,
        ml_classifier=trained_classifier,
    )
    pipeline_before = trained_classifier.pipeline
    config_before = trained_classifier.config
    classes_before = trained_classifier.classes

    result = pipeline.analyze(RAW_DESCRIPTION)

    assert result.completed_stages == (
        PipelineStage.VALIDATION,
        PipelineStage.PREPROCESSING,
        PipelineStage.ML_CLASSIFICATION,
    )
    assert result.skipped_stages == (
        PipelineStage.RULE_CLASSIFICATION,
        PipelineStage.ANOMALY_DETECTION,
        PipelineStage.ROOT_CAUSE_REASONING,
        PipelineStage.ROOT_CAUSE_REPORTING,
    )
    assert result.unavailable_stages == ()
    assert result.failed_stages == ()
    assert result.classification_result is None
    prediction = result.ml_prediction
    assert prediction is not None
    assert type(prediction) is PredictionResult
    assert prediction is result.stage_for(
        PipelineStage.ML_CLASSIFICATION
    ).value
    assert prediction.original_description == RAW_DESCRIPTION
    assert result.failure_record.original_description == RAW_DESCRIPTION
    assert result.failure_record.validated_description == (
        RAW_DESCRIPTION.strip()
    )

    assert len(calls) == 1
    called_engine, source, returned_prediction = calls[0]
    assert called_engine is trained_classifier
    assert source is result.failure_record
    assert returned_prediction is prediction
    assert pipeline.rule_engine is rule_engine
    assert pipeline.ml_classifier is trained_classifier
    assert pipeline.anomaly_detector is None
    assert trained_classifier.is_trained is True
    assert trained_classifier.pipeline is pipeline_before
    assert trained_classifier.config is config_before
    assert trained_classifier.classes == classes_before


def test_workflow_c_fitted_anomaly_only_preserves_provenance_and_state(
    fitted_anomaly_detector: AnomalyDetector,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[AnomalyDetector, object, AnomalyResult]] = []
    original_predict = AnomalyDetector.predict

    def _recording_predict(
        self: AnomalyDetector, source: object
    ) -> AnomalyResult:
        prediction = original_predict(self, source)  # type: ignore[arg-type]
        calls.append((self, source, prediction))
        return prediction

    def _forbidden(*args: object, **kwargs: object) -> object:
        raise AssertionError("pipeline must not fit or save detectors")

    class _NeverRuleEngine(RuleEngine):
        def evaluate(self, preprocessing_result: object) -> object:
            raise AssertionError("unselected rule engine must not run")

    class _NeverClassifier(MLClassifier):
        @property
        def is_trained(self) -> bool:
            raise AssertionError(
                "unselected ML classifier readiness must not be inspected"
            )

        def predict(self, source: object) -> PredictionResult:
            raise AssertionError("unselected ML classifier must not run")

    monkeypatch.setattr(AnomalyDetector, "predict", _recording_predict)
    monkeypatch.setattr(AnomalyDetector, "fit", _forbidden)
    monkeypatch.setattr(AnomalyDetector, "save", _forbidden)

    ml_classifier = _NeverClassifier()
    pipeline = FailureAnalysisPipeline(
        PipelineConfig([PipelineStage.ANOMALY_DETECTION]),
        rule_engine=_NeverRuleEngine(()),
        ml_classifier=ml_classifier,
        anomaly_detector=fitted_anomaly_detector,
    )
    config_before = fitted_anomaly_detector.config
    reference_before = fitted_anomaly_detector.reference_size
    vocabulary_before = fitted_anomaly_detector.vocabulary_size
    isolation_before = fitted_anomaly_detector.isolation_threshold
    novelty_before = fitted_anomaly_detector.novelty_threshold

    result = pipeline.analyze(RAW_DESCRIPTION)

    assert result.completed_stages == (
        PipelineStage.VALIDATION,
        PipelineStage.PREPROCESSING,
        PipelineStage.ANOMALY_DETECTION,
    )
    assert result.skipped_stages == (
        PipelineStage.RULE_CLASSIFICATION,
        PipelineStage.ML_CLASSIFICATION,
        PipelineStage.ROOT_CAUSE_REASONING,
        PipelineStage.ROOT_CAUSE_REPORTING,
    )
    assert result.classification_result is None
    assert result.ml_prediction is None
    anomaly = result.anomaly_result
    assert anomaly is not None
    assert type(anomaly) is AnomalyResult
    assert anomaly is result.stage_for(
        PipelineStage.ANOMALY_DETECTION
    ).value
    assert anomaly.original_description == RAW_DESCRIPTION
    assert anomaly.reference_size == reference_before

    assert len(calls) == 1
    called_engine, source, returned_anomaly = calls[0]
    assert called_engine is fitted_anomaly_detector
    assert source is result.failure_record
    assert returned_anomaly is anomaly
    assert pipeline.ml_classifier is ml_classifier
    assert pipeline.anomaly_detector is fitted_anomaly_detector
    assert fitted_anomaly_detector.is_trained is True
    assert fitted_anomaly_detector.config is config_before
    assert fitted_anomaly_detector.reference_size == reference_before
    assert fitted_anomaly_detector.vocabulary_size == vocabulary_before
    assert fitted_anomaly_detector.isolation_threshold == isolation_before
    assert fitted_anomaly_detector.novelty_threshold == novelty_before


def test_workflow_d_root_cause_only_uses_caller_hypotheses_and_reports(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    hypotheses = _workflow_hypotheses()
    expected_reasoning = RootCauseReasoner().evaluate(hypotheses)
    expected_report = RootCauseReporter().generate(expected_reasoning)

    reasoner_calls: list[tuple[RootCauseReasoner, tuple[object, ...], object]] = []
    reporter_calls: list[tuple[RootCauseReporter, object, object]] = []
    original_evaluate = RootCauseReasoner.evaluate
    original_generate = RootCauseReporter.generate

    def _recording_evaluate(
        self: RootCauseReasoner, supplied: object
    ) -> ReasoningResult:
        supplied_tuple = tuple(supplied)  # type: ignore[arg-type]
        reasoning = original_evaluate(self, supplied_tuple)
        reasoner_calls.append((self, supplied_tuple, reasoning))
        return reasoning

    def _recording_generate(
        self: RootCauseReporter, reasoning: object
    ) -> RootCauseReport:
        report = original_generate(self, reasoning)  # type: ignore[arg-type]
        reporter_calls.append((self, reasoning, report))
        return report

    class _NeverRuleEngine(RuleEngine):
        def evaluate(self, preprocessing_result: object) -> object:
            raise AssertionError("unselected rule engine must not run")

    class _NeverClassifier(MLClassifier):
        @property
        def is_trained(self) -> bool:
            raise AssertionError(
                "unselected ML classifier readiness must not be inspected"
            )

    class _NeverDetector(AnomalyDetector):
        @property
        def is_trained(self) -> bool:
            raise AssertionError(
                "unselected anomaly detector readiness must not be inspected"
            )

    monkeypatch.setattr(RootCauseReasoner, "evaluate", _recording_evaluate)
    monkeypatch.setattr(RootCauseReporter, "generate", _recording_generate)

    input_order = list(hypotheses)
    pipeline = FailureAnalysisPipeline(
        PipelineConfig(
            [
                PipelineStage.ROOT_CAUSE_REPORTING,
                PipelineStage.ROOT_CAUSE_REASONING,
            ]
        ),
        rule_engine=_NeverRuleEngine(()),
        ml_classifier=_NeverClassifier(),
        anomaly_detector=_NeverDetector(),
    )
    result = pipeline.analyze(
        "  Database connection refused  ", hypotheses=input_order
    )

    assert result.completed_stages == (
        PipelineStage.VALIDATION,
        PipelineStage.PREPROCESSING,
        PipelineStage.ROOT_CAUSE_REASONING,
        PipelineStage.ROOT_CAUSE_REPORTING,
    )
    assert result.skipped_stages == (
        PipelineStage.RULE_CLASSIFICATION,
        PipelineStage.ML_CLASSIFICATION,
        PipelineStage.ANOMALY_DETECTION,
    )
    assert result.classification_result is None
    assert result.ml_prediction is None
    assert result.anomaly_result is None
    reasoning = result.reasoning_result
    report = result.root_cause_report
    assert reasoning is not None
    assert report is not None
    assert type(reasoning) is ReasoningResult
    assert type(report) is RootCauseReport
    assert reasoning == expected_reasoning
    assert report == expected_report
    assert reasoning is result.stage_for(
        PipelineStage.ROOT_CAUSE_REASONING
    ).value
    assert report is result.stage_for(
        PipelineStage.ROOT_CAUSE_REPORTING
    ).value

    assert len(reasoner_calls) == 1
    reasoner, supplied_hypotheses, returned_reasoning = reasoner_calls[0]
    assert type(reasoner) is RootCauseReasoner
    assert supplied_hypotheses == tuple(input_order)
    assert all(
        supplied is original
        for supplied, original in zip(supplied_hypotheses, input_order)
    )
    assert returned_reasoning is reasoning
    assert len(reporter_calls) == 1
    reporter, supplied_reasoning, returned_report = reporter_calls[0]
    assert type(reporter) is RootCauseReporter
    assert supplied_reasoning is reasoning
    assert returned_report is report
    assert input_order == hypotheses

    assert reasoning.hypothesis_count == 5
    assert reasoning.ranking_status is RankingStatus.TIED_LEADERS
    assert reasoning.leader_ids == ("hyp-a-support", "hyp-b-support")
    assert report.hypothesis_ids == (
        "hyp-a-support",
        "hyp-b-support",
        "hyp-conflict",
        "hyp-context",
        "hyp-none",
    )
    assert report.ranking_status is RankingStatus.TIED_LEADERS
    assert report.leader_ids == ("hyp-a-support", "hyp-b-support")
    statuses = {
        assessment.hypothesis_id: assessment.status
        for assessment in reasoning.assessments
    }
    assert statuses == {
        "hyp-a-support": ReasoningStatus.SUPPORTED_BY_EVIDENCE,
        "hyp-b-support": ReasoningStatus.SUPPORTED_BY_EVIDENCE,
        "hyp-conflict": ReasoningStatus.CONFLICTING_EVIDENCE,
        "hyp-context": ReasoningStatus.INSUFFICIENT_EVIDENCE,
        "hyp-none": ReasoningStatus.INSUFFICIENT_EVIDENCE,
    }
    assert report.summary.hypothesis_count == 5
    assert report.summary.supported_by_evidence_count == 2
    assert report.summary.conflicting_evidence_count == 1
    assert report.summary.insufficient_evidence_count == 2
    assert report.summary.contradicted_by_evidence_count == 0
    assert report.summary.evidence_association_count == 5
    assert report.summary.supporting_association_count == 3
    assert report.summary.contradicting_association_count == 1
    assert report.summary.contextual_association_count == 1
    assert report.evidence_traces == tuple(
        trace
        for explanation in report.explanations
        for trace in explanation.evidence_traces
    )
    assert {trace.evidence_id for trace in report.evidence_traces} == {
        "ev-support-a",
        "ev-support-b",
        "ev-conflict-support",
        "ev-conflict-against",
    }
    original_evidence_ids = {
        link.evidence_id
        for hypothesis in hypotheses
        for link in hypothesis.evidence
    }
    assert all(
        trace.evidence_id in original_evidence_ids
        for trace in report.evidence_traces
    )

    assert report_from_dict(report_to_dict(report)) == report
    assert report_from_json(report_to_json(report)) == report


def test_root_cause_reasoning_without_reporting_selection() -> None:
    result = FailureAnalysisPipeline(
        PipelineConfig([PipelineStage.ROOT_CAUSE_REASONING])
    ).analyze(DESCRIPTION, hypotheses=_workflow_hypotheses())

    assert result.completed_stages == (
        PipelineStage.VALIDATION,
        PipelineStage.PREPROCESSING,
        PipelineStage.ROOT_CAUSE_REASONING,
    )
    assert result.reasoning_result is not None
    assert result.root_cause_report is None
    reporting = result.stage_for(PipelineStage.ROOT_CAUSE_REPORTING)
    assert reporting.status is StageStatus.SKIPPED
    assert reporting.reason is StageReason.NOT_SELECTED


@pytest.mark.parametrize("failure_policy", list(FailurePolicy))
def test_workflow_e_full_pipeline_preserves_identity_order_and_immutability(
    trained_classifier: MLClassifier,
    fitted_anomaly_detector: AnomalyDetector,
    monkeypatch: pytest.MonkeyPatch,
    failure_policy: FailurePolicy,
) -> None:
    hypotheses = _workflow_hypotheses()
    expected_record = FailureRecord.from_description(RAW_DESCRIPTION)
    expected_preprocessing = preprocess(expected_record)
    expected_classification = RuleEngine(DEFAULT_RULES).evaluate(
        expected_preprocessing
    )
    expected_prediction = trained_classifier.predict(expected_record)
    expected_anomaly = fitted_anomaly_detector.predict(expected_record)
    expected_reasoning = RootCauseReasoner().evaluate(hypotheses)
    expected_report = RootCauseReporter().generate(expected_reasoning)

    events: list[tuple[str, object, object]] = []
    original_rule_evaluate = RuleEngine.evaluate
    original_ml_predict = MLClassifier.predict
    original_anomaly_predict = AnomalyDetector.predict
    original_reasoning_evaluate = RootCauseReasoner.evaluate
    original_report_generate = RootCauseReporter.generate

    def _rule_evaluate(
        self: RuleEngine, preprocessing_result: object
    ) -> ClassificationResult:
        value = original_rule_evaluate(
            self, preprocessing_result  # type: ignore[arg-type]
        )
        events.append(("rule", preprocessing_result, value))
        return value

    def _ml_predict(
        self: MLClassifier, source: object
    ) -> PredictionResult:
        value = original_ml_predict(self, source)  # type: ignore[arg-type]
        events.append(("ml", source, value))
        return value

    def _anomaly_predict(
        self: AnomalyDetector, source: object
    ) -> AnomalyResult:
        value = original_anomaly_predict(
            self, source  # type: ignore[arg-type]
        )
        events.append(("anomaly", source, value))
        return value

    def _reasoning_evaluate(
        self: RootCauseReasoner, supplied: object
    ) -> ReasoningResult:
        supplied_tuple = tuple(supplied)  # type: ignore[arg-type]
        value = original_reasoning_evaluate(self, supplied_tuple)
        events.append(("reasoning", supplied_tuple, value))
        return value

    def _report_generate(
        self: RootCauseReporter, reasoning: object
    ) -> RootCauseReport:
        value = original_report_generate(
            self, reasoning  # type: ignore[arg-type]
        )
        events.append(("reporting", reasoning, value))
        return value

    def _forbidden(*args: object, **kwargs: object) -> object:
        raise AssertionError("pipeline must not train, fit, or persist engines")

    monkeypatch.setattr(RuleEngine, "evaluate", _rule_evaluate)
    monkeypatch.setattr(MLClassifier, "predict", _ml_predict)
    monkeypatch.setattr(AnomalyDetector, "predict", _anomaly_predict)
    monkeypatch.setattr(RootCauseReasoner, "evaluate", _reasoning_evaluate)
    monkeypatch.setattr(RootCauseReporter, "generate", _report_generate)
    monkeypatch.setattr(MLClassifier, "fit", _forbidden)
    monkeypatch.setattr(MLClassifier, "fit_and_evaluate", _forbidden)
    monkeypatch.setattr(MLClassifier, "save", _forbidden)
    monkeypatch.setattr(AnomalyDetector, "fit", _forbidden)
    monkeypatch.setattr(AnomalyDetector, "save", _forbidden)

    config = PipelineConfig(
        [
            PipelineStage.ROOT_CAUSE_REPORTING,
            PipelineStage.ANOMALY_DETECTION,
            PipelineStage.ROOT_CAUSE_REASONING,
            PipelineStage.ML_CLASSIFICATION,
            PipelineStage.RULE_CLASSIFICATION,
        ],
        failure_policy=failure_policy,
    )
    pipeline = FailureAnalysisPipeline(
        config,
        ml_classifier=trained_classifier,
        anomaly_detector=fitted_anomaly_detector,
    )
    rule_engine = pipeline.rule_engine
    rule_engine_rules = rule_engine.rules
    classifier_pipeline = trained_classifier.pipeline
    classifier_config = trained_classifier.config
    classifier_classes = trained_classifier.classes
    detector_config = fitted_anomaly_detector.config
    detector_reference = fitted_anomaly_detector.reference_size
    detector_vocabulary = fitted_anomaly_detector.vocabulary_size
    detector_isolation = fitted_anomaly_detector.isolation_threshold
    detector_novelty = fitted_anomaly_detector.novelty_threshold
    input_hypotheses = list(hypotheses)

    result = pipeline.analyze(RAW_DESCRIPTION, hypotheses=input_hypotheses)

    assert result.completed_stages == STAGE_ORDER
    assert result.skipped_stages == ()
    assert result.unavailable_stages == ()
    assert result.failed_stages == ()
    assert result.has_failures is False
    assert result.config is config

    stages = {stage.stage: stage for stage in result.stages}
    assert all(stage.status is StageStatus.COMPLETED for stage in result.stages)
    assert all(stage.reason is StageReason.COMPLETED for stage in result.stages)
    assert type(result.failure_record) is FailureRecord
    assert type(result.preprocessing_result) is type(expected_preprocessing)
    assert result.classification_result is not None
    assert type(result.classification_result) is ClassificationResult
    assert result.ml_prediction is not None
    assert type(result.ml_prediction) is PredictionResult
    assert result.anomaly_result is not None
    assert type(result.anomaly_result) is AnomalyResult
    assert result.reasoning_result is not None
    assert type(result.reasoning_result) is ReasoningResult
    assert result.root_cause_report is not None
    assert type(result.root_cause_report) is RootCauseReport

    assert result.failure_record == expected_record
    assert result.preprocessing_result == expected_preprocessing
    assert result.classification_result == expected_classification
    assert result.ml_prediction == expected_prediction
    assert result.anomaly_result == expected_anomaly
    assert result.reasoning_result == expected_reasoning
    assert result.root_cause_report == expected_report

    assert [name for name, _, _ in events] == [
        "rule",
        "ml",
        "anomaly",
        "reasoning",
        "reporting",
    ]
    rule_arg, rule_value = events[0][1], events[0][2]
    ml_arg, ml_value = events[1][1], events[1][2]
    anomaly_arg, anomaly_value = events[2][1], events[2][2]
    reasoning_arg, reasoning_value = events[3][1], events[3][2]
    report_arg, report_value = events[4][1], events[4][2]

    assert rule_arg is result.preprocessing_result
    assert ml_arg is result.failure_record
    assert anomaly_arg is result.failure_record
    assert ml_arg is anomaly_arg
    assert reasoning_arg == tuple(hypotheses)
    assert all(
        supplied is original
        for supplied, original in zip(reasoning_arg, hypotheses)  # type: ignore[arg-type]
    )
    assert report_arg is result.reasoning_result

    assert rule_value is result.classification_result
    assert ml_value is result.ml_prediction
    assert anomaly_value is result.anomaly_result
    assert reasoning_value is result.reasoning_result
    assert report_value is result.root_cause_report
    assert stages[PipelineStage.RULE_CLASSIFICATION].value is rule_value
    assert stages[PipelineStage.ML_CLASSIFICATION].value is ml_value
    assert stages[PipelineStage.ANOMALY_DETECTION].value is anomaly_value
    assert stages[PipelineStage.ROOT_CAUSE_REASONING].value is (
        reasoning_value
    )
    assert stages[PipelineStage.ROOT_CAUSE_REPORTING].value is report_value

    for original_description in (
        result.failure_record.original_description,
        result.preprocessing_result.original_description,
        result.classification_result.original_description,
        result.ml_prediction.original_description,
        result.anomaly_result.original_description,
    ):
        assert original_description == RAW_DESCRIPTION
    assert result.failure_record.validated_description == (
        RAW_DESCRIPTION.strip()
    )
    assert input_hypotheses == hypotheses

    assert pipeline.config is config
    assert pipeline.rule_engine is rule_engine
    assert pipeline.ml_classifier is trained_classifier
    assert pipeline.anomaly_detector is fitted_anomaly_detector
    assert rule_engine.rules is rule_engine_rules
    assert trained_classifier.pipeline is classifier_pipeline
    assert trained_classifier.config is classifier_config
    assert trained_classifier.classes == classifier_classes
    assert trained_classifier.is_trained is True
    assert fitted_anomaly_detector.config is detector_config
    assert fitted_anomaly_detector.is_trained is True
    assert fitted_anomaly_detector.reference_size == detector_reference
    assert fitted_anomaly_detector.vocabulary_size == detector_vocabulary
    assert (
        fitted_anomaly_detector.isolation_threshold == detector_isolation
    )
    assert fitted_anomaly_detector.novelty_threshold == detector_novelty

    payload = report_to_json(result.root_cause_report)
    assert payload == report_to_json(expected_report)
    assert report_from_json(payload) == expected_report

    second_result = pipeline.analyze(
        RAW_DESCRIPTION, hypotheses=list(reversed(hypotheses))
    )
    assert second_result == result
    assert second_result is not result
    assert hash(second_result) == hash(result)
    assert second_result.root_cause_report is not None
    assert report_to_json(second_result.root_cause_report) == payload
    assert len(events) == 10
    assert [name for name, _, _ in events] == [
        "rule",
        "ml",
        "anomaly",
        "reasoning",
        "reporting",
        "rule",
        "ml",
        "anomaly",
        "reasoning",
        "reporting",
    ]
    assert second_result.failure_record is not result.failure_record
    assert second_result.preprocessing_result is not (
        result.preprocessing_result
    )
    assert second_result.classification_result is not (
        result.classification_result
    )
    assert second_result.ml_prediction is not result.ml_prediction
    assert second_result.anomaly_result is not result.anomaly_result
    assert second_result.reasoning_result is not result.reasoning_result
    assert second_result.root_cause_report is not result.root_cause_report

    assert trained_classifier.pipeline is classifier_pipeline
    assert fitted_anomaly_detector.reference_size == detector_reference
    assert fitted_anomaly_detector.isolation_threshold == detector_isolation


def test_unmatched_rule_does_not_block_independent_stages(
    trained_classifier: MLClassifier,
    fitted_anomaly_detector: AnomalyDetector,
) -> None:
    description = "qzxjkv wmplf"
    hypotheses = _workflow_hypotheses()
    expected_report = RootCauseReporter().generate(
        RootCauseReasoner().evaluate(hypotheses)
    )
    pipeline = FailureAnalysisPipeline(
        PipelineConfig(_all_optional_stages()),
        ml_classifier=trained_classifier,
        anomaly_detector=fitted_anomaly_detector,
    )

    result = pipeline.analyze(description, hypotheses=hypotheses)

    assert result.completed_stages == STAGE_ORDER
    assert result.has_failures is False
    classification = result.classification_result
    assert classification is not None
    assert classification.status is ClassificationStatus.UNMATCHED
    assert classification.category is None
    assert classification.matched_rule_id is None
    assert classification.matches == ()
    assert classification.original_description == description
    assert result.ml_prediction is not None
    assert result.ml_prediction.original_description == description
    assert result.anomaly_result is not None
    assert result.anomaly_result.original_description == description
    assert result.root_cause_report == expected_report
    assert report_from_json(
        report_to_json(result.root_cause_report)
    ) == expected_report


def test_root_cause_report_serialization_roundtrip_and_malformed_payloads() -> (
    None
):
    result = FailureAnalysisPipeline(
        PipelineConfig(
            [
                PipelineStage.ROOT_CAUSE_REASONING,
                PipelineStage.ROOT_CAUSE_REPORTING,
            ]
        )
    ).analyze(DESCRIPTION, hypotheses=_workflow_hypotheses())
    report = result.root_cause_report
    assert report is not None
    data = report_to_dict(report)
    payload = report_to_json(report)
    assert report_from_dict(copy.deepcopy(data)) == report
    assert report_from_json(payload) == report

    bad_schema = copy.deepcopy(data)
    bad_schema["schema"] = "fuckkit.root_cause.report.v2"
    bad_version = copy.deepcopy(data)
    bad_version["schema_version"] = 999
    bad_methodology = copy.deepcopy(data)
    bad_methodology["methodology"] = "other_methodology"
    bad_limitations = copy.deepcopy(data)
    bad_limitations["limitations"] = []
    missing_summary = copy.deepcopy(data)
    del missing_summary["summary"]
    bad_summary = copy.deepcopy(data)
    bad_summary["summary"]["hypothesis_count"] = 999  # type: ignore[index]
    bad_ranking = copy.deepcopy(data)
    bad_ranking["ranking_explanation"]["leader_ids"] = [  # type: ignore[index]
        "hyp-a-support"
    ]
    bad_explanation = copy.deepcopy(data)
    bad_explanation["explanations"][0]["hypothesis_id"] = "tampered"  # type: ignore[index]

    for malformed in (
        bad_schema,
        bad_version,
        bad_methodology,
        bad_limitations,
        missing_summary,
        bad_summary,
        bad_ranking,
        bad_explanation,
    ):
        with pytest.raises(ReportSerializationError):
            report_from_dict(malformed)

    for malformed_payload in (
        "{not valid json",
        "[]",
        '{"schema": NaN}',
        '{"schema": "fuckkit.root_cause.report.v1", '
        '"schema": "fuckkit.root_cause.report.v1"}',
    ):
        with pytest.raises(ReportSerializationError):
            report_from_json(malformed_payload)

    assert report_to_dict(report) == data
    assert report_to_json(report) == payload
    assert report_from_json(payload) == report


def test_real_anomaly_stopword_only_failure_respects_failure_policy(
    trained_classifier: MLClassifier,
    fitted_anomaly_detector: AnomalyDetector,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    description = "the and or"
    assert validate_description(description) == description
    hypotheses = _workflow_hypotheses()
    expected_report = RootCauseReporter().generate(
        RootCauseReasoner().evaluate(hypotheses)
    )
    base_config = PipelineConfig(_all_optional_stages())

    recorded = FailureAnalysisPipeline(
        PipelineConfig(
            _all_optional_stages(), failure_policy=FailurePolicy.RECORD
        ),
        ml_classifier=trained_classifier,
        anomaly_detector=fitted_anomaly_detector,
    ).analyze(description, hypotheses=hypotheses)

    assert recorded.completed_stages == (
        PipelineStage.VALIDATION,
        PipelineStage.PREPROCESSING,
        PipelineStage.RULE_CLASSIFICATION,
        PipelineStage.ML_CLASSIFICATION,
        PipelineStage.ROOT_CAUSE_REASONING,
        PipelineStage.ROOT_CAUSE_REPORTING,
    )
    anomaly_stage = recorded.stage_for(PipelineStage.ANOMALY_DETECTION)
    assert anomaly_stage.status is StageStatus.FAILED
    assert anomaly_stage.reason is StageReason.ENGINE_ERROR
    assert anomaly_stage.value is None
    assert anomaly_stage.error_type == "AnomalyFeatureError"
    assert anomaly_stage.error_message is not None
    assert "no usable feature tokens" in anomaly_stage.error_message
    assert recorded.anomaly_result is None
    assert recorded.failed_stages == (PipelineStage.ANOMALY_DETECTION,)
    assert recorded.has_failures is True
    assert recorded.root_cause_report == expected_report

    consumed: list[str] = []
    rule_calls: list[str] = []
    ml_calls: list[str] = []
    original_rule = RuleEngine.evaluate

    def _record_rule(
        self: RuleEngine, preprocessing_result: object
    ) -> ClassificationResult:
        rule_calls.append("rule")
        return original_rule(self, preprocessing_result)  # type: ignore[arg-type]

    original_ml = MLClassifier.predict

    def _record_ml(
        self: MLClassifier, source: object
    ) -> PredictionResult:
        ml_calls.append("ml")
        return original_ml(self, source)  # type: ignore[arg-type]

    monkeypatch.setattr(RuleEngine, "evaluate", _record_rule)
    monkeypatch.setattr(MLClassifier, "predict", _record_ml)

    def _hypotheses() -> object:
        consumed.append("started")
        for hypothesis in hypotheses:
            yield hypothesis

    raising_pipeline = FailureAnalysisPipeline(
        PipelineConfig(
            _all_optional_stages(), failure_policy=FailurePolicy.RAISE
        ),
        ml_classifier=trained_classifier,
        anomaly_detector=fitted_anomaly_detector,
    )
    with pytest.raises(AnomalyFeatureError):
        raising_pipeline.analyze(
            description, hypotheses=_hypotheses()  # type: ignore[arg-type]
        )
    assert rule_calls == ["rule"]
    assert ml_calls == ["ml"]
    assert consumed == []
    assert base_config.failure_policy is FailurePolicy.RECORD
