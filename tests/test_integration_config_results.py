"""Unit tests for integration configuration, stage results, and result contracts."""

from __future__ import annotations

from dataclasses import FrozenInstanceError, replace

import pytest

from fuckkit import (
    DEFAULT_PIPELINE_STAGES,
    DEFAULT_RULES,
    OPTIONAL_STAGES,
    STAGE_ORDER,
    ClassificationResult,
    Evidence,
    EvidenceRole,
    EvidenceType,
    FailureAnalysisResult,
    FailurePolicy,
    FailureRecord,
    HypothesisEvidence,
    IntegrationConfigurationError,
    IntegrationError,
    InvalidAnalysisResultError,
    InvalidStageResultError,
    PipelineConfig,
    PipelineStage,
    PreprocessingResult,
    RootCauseHypothesis,
    RootCauseReasoner,
    RootCauseReporter,
    RuleEngine,
    StageReason,
    StageResult,
    StageStatus,
    preprocess,
)

CORE_STAGES = (
    PipelineStage.VALIDATION,
    PipelineStage.PREPROCESSING,
)
DESCRIPTION = "Database connection refused"


def _record(description: str = DESCRIPTION) -> FailureRecord:
    return FailureRecord.from_description(description)


def _preprocessed(description: str = DESCRIPTION) -> PreprocessingResult:
    return preprocess(_record(description))


def _classification() -> ClassificationResult:
    return RuleEngine(DEFAULT_RULES).evaluate(_preprocessed())


def _completed(
    stage: PipelineStage, value: object | None = None
) -> StageResult:
    if value is None:
        if stage is PipelineStage.VALIDATION:
            value = _record()
        elif stage is PipelineStage.PREPROCESSING:
            value = _preprocessed()
        elif stage is PipelineStage.RULE_CLASSIFICATION:
            value = _classification()
        else:
            raise AssertionError(f"no default value for {stage}")
    return StageResult(
        stage=stage,
        status=StageStatus.COMPLETED,
        reason=StageReason.COMPLETED,
        detail="Completed for test.",
        value=value,
    )


def _skipped(
    stage: PipelineStage, reason: StageReason = StageReason.NOT_SELECTED
) -> StageResult:
    return StageResult(
        stage=stage,
        status=StageStatus.SKIPPED,
        reason=reason,
        detail="Skipped for test.",
    )


def _unavailable(
    stage: PipelineStage,
    reason: StageReason = StageReason.ENGINE_NOT_CONFIGURED,
) -> StageResult:
    return StageResult(
        stage=stage,
        status=StageStatus.UNAVAILABLE,
        reason=reason,
        detail="Unavailable for test.",
    )


def _failed(stage: PipelineStage) -> StageResult:
    return StageResult(
        stage=stage,
        status=StageStatus.FAILED,
        reason=StageReason.ENGINE_ERROR,
        detail="Failed for test.",
        error_type="RuntimeError",
        error_message="simulated failure",
    )


def _build_result(
    config: PipelineConfig | None = None,
    overrides: dict[PipelineStage, StageResult] | None = None,
) -> FailureAnalysisResult:
    if config is None:
        config = PipelineConfig()
    stages: dict[PipelineStage, StageResult] = {
        PipelineStage.VALIDATION: _completed(PipelineStage.VALIDATION),
        PipelineStage.PREPROCESSING: _completed(PipelineStage.PREPROCESSING),
        PipelineStage.RULE_CLASSIFICATION: _skipped(
            PipelineStage.RULE_CLASSIFICATION
        ),
        PipelineStage.ML_CLASSIFICATION: _skipped(
            PipelineStage.ML_CLASSIFICATION
        ),
        PipelineStage.ANOMALY_DETECTION: _skipped(
            PipelineStage.ANOMALY_DETECTION
        ),
        PipelineStage.ROOT_CAUSE_REASONING: _skipped(
            PipelineStage.ROOT_CAUSE_REASONING
        ),
        PipelineStage.ROOT_CAUSE_REPORTING: _skipped(
            PipelineStage.ROOT_CAUSE_REPORTING
        ),
    }
    if config.includes(PipelineStage.RULE_CLASSIFICATION):
        stages[PipelineStage.RULE_CLASSIFICATION] = _completed(
            PipelineStage.RULE_CLASSIFICATION
        )
    if overrides:
        stages.update(overrides)
    return FailureAnalysisResult(
        config=config,
        stages=tuple(stages[stage] for stage in STAGE_ORDER),
    )


def _sample_hypothesis(hypothesis_id: str = "hyp-1") -> RootCauseHypothesis:
    evidence = Evidence(
        evidence_id=f"ev-{hypothesis_id}",
        evidence_type=EvidenceType.OBSERVATION,
        content="Database connection refused during request handling.",
        source="integration-test",
    )
    return RootCauseHypothesis(
        hypothesis_id=hypothesis_id,
        description="Database outage caused the failure.",
        evidence=(
            HypothesisEvidence(evidence=evidence, role=EvidenceRole.SUPPORTS),
        ),
    )


# ---------------------------------------------------------------------------
# Enums, constants, errors, and configuration
# ---------------------------------------------------------------------------


def test_pipeline_enums_and_constants_are_stable() -> None:
    assert [stage.value for stage in PipelineStage] == [
        "validation",
        "preprocessing",
        "rule_classification",
        "ml_classification",
        "anomaly_detection",
        "root_cause_reasoning",
        "root_cause_reporting",
    ]
    assert STAGE_ORDER == tuple(PipelineStage)
    assert OPTIONAL_STAGES == frozenset(STAGE_ORDER) - frozenset(CORE_STAGES)
    assert DEFAULT_PIPELINE_STAGES == frozenset(
        {PipelineStage.RULE_CLASSIFICATION}
    )
    assert [policy.value for policy in FailurePolicy] == ["record", "raise"]
    assert [status.value for status in StageStatus] == [
        "completed",
        "skipped",
        "unavailable",
        "failed",
    ]
    assert [reason.value for reason in StageReason] == [
        "completed",
        "not_selected",
        "no_hypotheses",
        "prerequisite_not_completed",
        "engine_not_configured",
        "engine_not_ready",
        "dependency_unavailable",
        "engine_error",
    ]


def test_config_defaults_selection_and_immutability() -> None:
    config = PipelineConfig()
    assert config.stages == DEFAULT_PIPELINE_STAGES
    assert config.failure_policy is FailurePolicy.RECORD
    assert config.includes(PipelineStage.RULE_CLASSIFICATION) is True
    assert config.includes(PipelineStage.ML_CLASSIFICATION) is False
    assert config.includes(PipelineStage.VALIDATION) is False
    assert config.includes(PipelineStage.PREPROCESSING) is False
    assert PipelineConfig(None) == config
    assert hash(PipelineConfig()) == hash(config)

    with pytest.raises(FrozenInstanceError):
        config.stages = frozenset()  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        config.failure_policy = FailurePolicy.RAISE  # type: ignore[misc]
    with pytest.raises(TypeError):
        config.includes("rule_classification")  # type: ignore[arg-type]

    selected = PipelineConfig(
        [
            PipelineStage.ROOT_CAUSE_REPORTING,
            PipelineStage.ROOT_CAUSE_REASONING,
            PipelineStage.ML_CLASSIFICATION,
            PipelineStage.ML_CLASSIFICATION,
        ],
        failure_policy=FailurePolicy.RAISE,
    )
    assert selected.stages == frozenset(
        {
            PipelineStage.ROOT_CAUSE_REPORTING,
            PipelineStage.ROOT_CAUSE_REASONING,
            PipelineStage.ML_CLASSIFICATION,
        }
    )
    assert selected.failure_policy is FailurePolicy.RAISE
    assert PipelineConfig(()).stages == frozenset()


def test_config_rejects_selecting_core_stages() -> None:
    with pytest.raises(IntegrationConfigurationError, match="validation"):
        PipelineConfig([PipelineStage.VALIDATION])
    with pytest.raises(
        IntegrationConfigurationError, match="preprocessing"
    ):
        PipelineConfig([PipelineStage.PREPROCESSING])
    with pytest.raises(IntegrationConfigurationError, match="validation"):
        PipelineConfig(
            [
                PipelineStage.VALIDATION,
                PipelineStage.PREPROCESSING,
                PipelineStage.RULE_CLASSIFICATION,
            ]
        )


def test_config_requires_reasoning_for_reporting() -> None:
    with pytest.raises(
        IntegrationConfigurationError, match="root_cause_reporting"
    ):
        PipelineConfig([PipelineStage.ROOT_CAUSE_REPORTING])
    config = PipelineConfig(
        [
            PipelineStage.ROOT_CAUSE_REASONING,
            PipelineStage.ROOT_CAUSE_REPORTING,
        ]
    )
    assert config.includes(PipelineStage.ROOT_CAUSE_REASONING)
    assert config.includes(PipelineStage.ROOT_CAUSE_REPORTING)


@pytest.mark.parametrize(
    "stages",
    [
        PipelineStage.RULE_CLASSIFICATION,
        "rule_classification",
        b"rule_classification",
        42,
        object(),
        [PipelineStage.RULE_CLASSIFICATION, "ml_classification"],
        [None],
    ],
)
def test_config_rejects_invalid_stage_collections(stages: object) -> None:
    with pytest.raises(TypeError):
        PipelineConfig(stages)  # type: ignore[arg-type]


def test_config_rejects_string_that_is_not_iterable_of_stages() -> None:
    with pytest.raises(TypeError, match="single str"):
        PipelineConfig("rule_classification")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="single PipelineStage"):
        PipelineConfig(
            PipelineStage.RULE_CLASSIFICATION  # type: ignore[arg-type]
        )


@pytest.mark.parametrize("policy", ["record", "raise", 1, None])
def test_config_rejects_invalid_failure_policy(policy: object) -> None:
    with pytest.raises(TypeError, match="failure_policy"):
        PipelineConfig(failure_policy=policy)  # type: ignore[arg-type]


def test_integration_error_hierarchy() -> None:
    assert issubclass(IntegrationError, Exception)
    for error_type in (
        IntegrationConfigurationError,
        InvalidStageResultError,
        InvalidAnalysisResultError,
    ):
        assert issubclass(error_type, IntegrationError)
        assert issubclass(error_type, ValueError)


# ---------------------------------------------------------------------------
# StageResult contract
# ---------------------------------------------------------------------------


def test_stage_result_valid_completed_skipped_unavailable_failed() -> None:
    record = _record()
    completed = StageResult(
        stage=PipelineStage.VALIDATION,
        status=StageStatus.COMPLETED,
        reason=StageReason.COMPLETED,
        detail="  validated  ",
        value=record,
    )
    assert completed.detail == "validated"
    assert completed.value is record
    assert completed.error_type is None
    assert completed.error_message is None
    with pytest.raises(FrozenInstanceError):
        completed.status = StageStatus.SKIPPED  # type: ignore[misc]

    skipped = StageResult(
        stage=PipelineStage.RULE_CLASSIFICATION,
        status=StageStatus.SKIPPED,
        reason=StageReason.NOT_SELECTED,
        detail="  skipped  ",
    )
    assert skipped.detail == "skipped"
    assert skipped.value is None
    assert skipped.error_type is None

    unavailable = StageResult(
        stage=PipelineStage.ML_CLASSIFICATION,
        status=StageStatus.UNAVAILABLE,
        reason=StageReason.ENGINE_NOT_CONFIGURED,
        detail="  engine absent  ",
    )
    assert unavailable.value is None
    assert unavailable.error_type is None

    failed = StageResult(
        stage=PipelineStage.ANOMALY_DETECTION,
        status=StageStatus.FAILED,
        reason=StageReason.ENGINE_ERROR,
        detail="  scoring failed  ",
        error_type="  RuntimeError  ",
        error_message="  model exploded  ",
    )
    assert failed.detail == "scoring failed"
    assert failed.value is None
    assert failed.error_type == "RuntimeError"
    assert failed.error_message == "model exploded"


def test_stage_result_rejects_wrong_field_types() -> None:
    valid = {
        "stage": PipelineStage.VALIDATION,
        "status": StageStatus.COMPLETED,
        "reason": StageReason.COMPLETED,
        "detail": "ok",
        "value": _record(),
    }
    for field_name, bad_value in (
        ("stage", "validation"),
        ("status", "completed"),
        ("reason", "completed"),
        ("detail", 42),
    ):
        kwargs = dict(valid)
        kwargs[field_name] = bad_value
        with pytest.raises(TypeError, match=field_name):
            StageResult(**kwargs)  # type: ignore[arg-type]

    with pytest.raises(TypeError, match="error_type"):
        StageResult(
            stage=PipelineStage.ML_CLASSIFICATION,
            status=StageStatus.FAILED,
            reason=StageReason.ENGINE_ERROR,
            detail="failed",
            error_type=123,  # type: ignore[arg-type]
            error_message="message",
        )
    with pytest.raises(TypeError, match="error_message"):
        StageResult(
            stage=PipelineStage.ML_CLASSIFICATION,
            status=StageStatus.FAILED,
            reason=StageReason.ENGINE_ERROR,
            detail="failed",
            error_type="RuntimeError",
            error_message=123,  # type: ignore[arg-type]
        )


@pytest.mark.parametrize("detail", ["", "   "])
def test_stage_result_rejects_empty_detail(detail: str) -> None:
    with pytest.raises(InvalidStageResultError, match="detail"):
        StageResult(
            stage=PipelineStage.VALIDATION,
            status=StageStatus.COMPLETED,
            reason=StageReason.COMPLETED,
            detail=detail,
            value=_record(),
        )


def test_stage_result_rejects_inconsistent_completed_values() -> None:
    with pytest.raises(InvalidStageResultError, match="reason 'completed'"):
        StageResult(
            stage=PipelineStage.VALIDATION,
            status=StageStatus.COMPLETED,
            reason=StageReason.NOT_SELECTED,
            detail="ok",
            value=_record(),
        )
    with pytest.raises(InvalidStageResultError, match="must carry a value"):
        StageResult(
            stage=PipelineStage.VALIDATION,
            status=StageStatus.COMPLETED,
            reason=StageReason.COMPLETED,
            detail="ok",
        )
    with pytest.raises(InvalidStageResultError, match="FailureRecord"):
        _completed(
            PipelineStage.VALIDATION, value=_preprocessed()
        )
    with pytest.raises(InvalidStageResultError, match="PreprocessingResult"):
        _completed(
            PipelineStage.PREPROCESSING, value=_classification()
        )
    with pytest.raises(InvalidStageResultError, match="error details"):
        StageResult(
            stage=PipelineStage.VALIDATION,
            status=StageStatus.COMPLETED,
            reason=StageReason.COMPLETED,
            detail="ok",
            value=_record(),
            error_type="RuntimeError",
            error_message="message",
        )


def test_stage_result_rejects_inconsistent_skipped_and_unavailable() -> None:
    with pytest.raises(InvalidStageResultError, match="skipped.*reason"):
        StageResult(
            stage=PipelineStage.RULE_CLASSIFICATION,
            status=StageStatus.SKIPPED,
            reason=StageReason.COMPLETED,
            detail="skipped",
        )
    with pytest.raises(InvalidStageResultError, match="must not carry a value"):
        StageResult(
            stage=PipelineStage.RULE_CLASSIFICATION,
            status=StageStatus.SKIPPED,
            reason=StageReason.NOT_SELECTED,
            detail="skipped",
            value=_classification(),
        )
    with pytest.raises(InvalidStageResultError, match="error details"):
        StageResult(
            stage=PipelineStage.RULE_CLASSIFICATION,
            status=StageStatus.SKIPPED,
            reason=StageReason.NOT_SELECTED,
            detail="skipped",
            error_type="RuntimeError",
            error_message="message",
        )
    with pytest.raises(InvalidStageResultError, match="unavailable.*reason"):
        StageResult(
            stage=PipelineStage.ML_CLASSIFICATION,
            status=StageStatus.UNAVAILABLE,
            reason=StageReason.NOT_SELECTED,
            detail="unavailable",
        )
    with pytest.raises(InvalidStageResultError, match="must not carry a value"):
        StageResult(
            stage=PipelineStage.ML_CLASSIFICATION,
            status=StageStatus.UNAVAILABLE,
            reason=StageReason.ENGINE_NOT_CONFIGURED,
            detail="unavailable",
            value=_classification(),
        )
    with pytest.raises(InvalidStageResultError, match="error details"):
        StageResult(
            stage=PipelineStage.ML_CLASSIFICATION,
            status=StageStatus.UNAVAILABLE,
            reason=StageReason.ENGINE_NOT_CONFIGURED,
            detail="unavailable",
            error_type="RuntimeError",
            error_message="message",
        )


def test_stage_result_rejects_inconsistent_failed() -> None:
    with pytest.raises(InvalidStageResultError, match="engine_error"):
        StageResult(
            stage=PipelineStage.ANOMALY_DETECTION,
            status=StageStatus.FAILED,
            reason=StageReason.COMPLETED,
            detail="failed",
            error_type="RuntimeError",
            error_message="message",
        )
    with pytest.raises(
        InvalidStageResultError, match="error_type and error_message"
    ):
        StageResult(
            stage=PipelineStage.ANOMALY_DETECTION,
            status=StageStatus.FAILED,
            reason=StageReason.ENGINE_ERROR,
            detail="failed",
        )
    with pytest.raises(InvalidStageResultError, match="error_message"):
        StageResult(
            stage=PipelineStage.ANOMALY_DETECTION,
            status=StageStatus.FAILED,
            reason=StageReason.ENGINE_ERROR,
            detail="failed",
            error_type="RuntimeError",
            error_message="   ",
        )
    with pytest.raises(InvalidStageResultError, match="must not carry a value"):
        StageResult(
            stage=PipelineStage.ANOMALY_DETECTION,
            status=StageStatus.FAILED,
            reason=StageReason.ENGINE_ERROR,
            detail="failed",
            value=_preprocessed(),
            error_type="RuntimeError",
            error_message="message",
        )


# ---------------------------------------------------------------------------
# FailureAnalysisResult contract
# ---------------------------------------------------------------------------


def test_valid_result_exposes_native_outputs_and_stage_sets() -> None:
    result = _build_result(
        overrides={
            PipelineStage.RULE_CLASSIFICATION: _completed(
                PipelineStage.RULE_CLASSIFICATION
            )
        }
    )
    assert result.config == PipelineConfig()
    assert isinstance(result.stages, tuple)
    assert tuple(stage.stage for stage in result.stages) == STAGE_ORDER
    assert result.stage_for(PipelineStage.VALIDATION) is result.stages[0]
    assert result.failure_record == _record()
    assert result.preprocessing_result == _preprocessed()
    assert result.classification_result == _classification()
    assert (
        result.classification_result
        is result.stage_for(PipelineStage.RULE_CLASSIFICATION).value
    )
    assert result.ml_prediction is None
    assert result.anomaly_result is None
    assert result.reasoning_result is None
    assert result.root_cause_report is None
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

    with pytest.raises(TypeError, match="stage must be a PipelineStage"):
        result.stage_for("validation")  # type: ignore[arg-type]
    with pytest.raises(FrozenInstanceError):
        result.config = PipelineConfig(())  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        result.stages = ()  # type: ignore[misc]


def test_result_rejects_invalid_container_types() -> None:
    stages = _build_result().stages
    with pytest.raises(TypeError, match="config"):
        FailureAnalysisResult(
            config="config",  # type: ignore[arg-type]
            stages=stages,
        )
    with pytest.raises(TypeError, match="tuple of StageResult"):
        FailureAnalysisResult(
            config=PipelineConfig(),
            stages=list(stages),  # type: ignore[arg-type]
        )
    with pytest.raises(TypeError, match="tuple of StageResult"):
        FailureAnalysisResult(
            config=PipelineConfig(),
            stages=(*stages[:-1], "not-a-stage"),  # type: ignore[arg-type]
        )


def test_result_requires_exact_canonical_stage_order() -> None:
    stages = _build_result().stages
    with pytest.raises(InvalidAnalysisResultError, match="exactly one"):
        FailureAnalysisResult(
            config=PipelineConfig(),
            stages=tuple(reversed(stages)),
        )
    with pytest.raises(InvalidAnalysisResultError, match="exactly one"):
        FailureAnalysisResult(
            config=PipelineConfig(),
            stages=stages[:-1],
        )
    with pytest.raises(InvalidAnalysisResultError, match="exactly one"):
        FailureAnalysisResult(
            config=PipelineConfig(),
            stages=(*stages, stages[0]),
        )


def test_result_requires_completed_core_stages_and_matching_preprocessing() -> (
    None
):
    with pytest.raises(InvalidAnalysisResultError, match="validation stage"):
        _build_result(
            overrides={
                PipelineStage.VALIDATION: _skipped(
                    PipelineStage.VALIDATION
                )
            }
        )
    with pytest.raises(
        InvalidAnalysisResultError, match="preprocessing stage"
    ):
        _build_result(
            overrides={
                PipelineStage.PREPROCESSING: _skipped(
                    PipelineStage.PREPROCESSING
                )
            }
        )

    mismatched_record = _record("Different description")
    with pytest.raises(
        InvalidAnalysisResultError, match="FailureRecord"
    ):
        _build_result(
            overrides={
                PipelineStage.VALIDATION: _completed(
                    PipelineStage.VALIDATION, mismatched_record
                )
            }
        )

    altered_preprocessing = replace(
        _preprocessed(), validated_description="altered text"
    )
    with pytest.raises(
        InvalidAnalysisResultError, match="FailureRecord"
    ):
        _build_result(
            overrides={
                PipelineStage.PREPROCESSING: _completed(
                    PipelineStage.PREPROCESSING, altered_preprocessing
                )
            }
        )


def test_result_requires_valid_canonical_validation_record() -> None:
    unpadded = FailureRecord(
        original_description="raw text",
        validated_description=" raw text ",
    )
    with pytest.raises(InvalidAnalysisResultError, match="normalized"):
        _build_result(
            overrides={
                PipelineStage.VALIDATION: _completed(
                    PipelineStage.VALIDATION, unpadded
                ),
                PipelineStage.PREPROCESSING: _completed(
                    PipelineStage.PREPROCESSING, preprocess(unpadded)
                ),
            }
        )

    invalid_text = FailureRecord(
        original_description="raw text",
        validated_description="---",
    )
    invalid_preprocessing = replace(
        _preprocessed("raw text"), validated_description="---"
    )
    with pytest.raises(
        InvalidAnalysisResultError, match="valid validated description"
    ):
        _build_result(
            overrides={
                PipelineStage.VALIDATION: _completed(
                    PipelineStage.VALIDATION, invalid_text
                ),
                PipelineStage.PREPROCESSING: _completed(
                    PipelineStage.PREPROCESSING, invalid_preprocessing
                ),
            }
        )

    non_text = FailureRecord(
        original_description=123,  # type: ignore[arg-type]
        validated_description="valid text",
    )
    non_text_preprocessing = replace(
        _preprocessed("valid text"), original_description=123
    )
    with pytest.raises(InvalidAnalysisResultError, match="must be a str"):
        _build_result(
            overrides={
                PipelineStage.VALIDATION: _completed(
                    PipelineStage.VALIDATION, non_text
                ),
                PipelineStage.PREPROCESSING: _completed(
                    PipelineStage.PREPROCESSING, non_text_preprocessing
                ),
            }
        )


def test_result_requires_unselected_stages_to_be_skipped_not_selected() -> None:
    with pytest.raises(InvalidAnalysisResultError, match="unselected stage"):
        _build_result(
            config=PipelineConfig(()),
            overrides={
                PipelineStage.RULE_CLASSIFICATION: _completed(
                    PipelineStage.RULE_CLASSIFICATION
                )
            },
        )
    with pytest.raises(InvalidAnalysisResultError, match="unselected stage"):
        _build_result(
            overrides={
                PipelineStage.ML_CLASSIFICATION: _unavailable(
                    PipelineStage.ML_CLASSIFICATION
                )
            }
        )
    with pytest.raises(InvalidAnalysisResultError, match="unselected stage"):
        _build_result(
            overrides={
                PipelineStage.ROOT_CAUSE_REASONING: _skipped(
                    PipelineStage.ROOT_CAUSE_REASONING,
                    StageReason.NO_HYPOTHESES,
                )
            }
        )


@pytest.mark.parametrize(
    "stage",
    [
        PipelineStage.RULE_CLASSIFICATION,
        PipelineStage.ML_CLASSIFICATION,
        PipelineStage.ANOMALY_DETECTION,
    ],
)
def test_result_selected_rule_ml_anomaly_status_constraints(
    stage: PipelineStage,
) -> None:
    config = PipelineConfig([stage])
    if stage is PipelineStage.RULE_CLASSIFICATION:
        with pytest.raises(InvalidAnalysisResultError, match="completed or"):
            _build_result(
                config=config,
                overrides={
                    PipelineStage.RULE_CLASSIFICATION: _unavailable(
                        stage
                    )
                },
            )
        failed = _build_result(
            config=config,
            overrides={stage: _failed(stage)},
        )
        assert failed.failed_stages == (stage,)
        assert failed.has_failures is True
        assert failed.classification_result is None
        return

    with pytest.raises(InvalidAnalysisResultError, match="must not be skipped"):
        _build_result(config=config)
    unavailable = _build_result(
        config=config,
        overrides={
            stage: _unavailable(
                stage, StageReason.ENGINE_NOT_CONFIGURED
            )
        },
    )
    assert unavailable.unavailable_stages == (stage,)
    failed = _build_result(
        config=config,
        overrides={stage: _failed(stage)},
    )
    assert failed.failed_stages == (stage,)
    assert failed.has_failures is True


def test_result_selected_reasoning_status_constraints() -> None:
    config = PipelineConfig([PipelineStage.ROOT_CAUSE_REASONING])
    with pytest.raises(InvalidAnalysisResultError, match="cannot be unavailable"):
        _build_result(
            config=config,
            overrides={
                PipelineStage.ROOT_CAUSE_REASONING: _unavailable(
                    PipelineStage.ROOT_CAUSE_REASONING
                )
            },
        )
    with pytest.raises(InvalidAnalysisResultError, match="no_hypotheses"):
        _build_result(config=config)
    skipped = _build_result(
        config=config,
        overrides={
            PipelineStage.ROOT_CAUSE_REASONING: _skipped(
                PipelineStage.ROOT_CAUSE_REASONING,
                StageReason.NO_HYPOTHESES,
            )
        },
    )
    assert skipped.skipped_stages == (
        PipelineStage.RULE_CLASSIFICATION,
        PipelineStage.ML_CLASSIFICATION,
        PipelineStage.ANOMALY_DETECTION,
        PipelineStage.ROOT_CAUSE_REASONING,
        PipelineStage.ROOT_CAUSE_REPORTING,
    )

    empty_reasoning = RootCauseReasoner().evaluate(())
    with pytest.raises(
        InvalidAnalysisResultError, match="at least one hypothesis"
    ):
        _build_result(
            config=config,
            overrides={
                PipelineStage.ROOT_CAUSE_REASONING: _completed(
                    PipelineStage.ROOT_CAUSE_REASONING, empty_reasoning
                )
            },
        )

    reasoning = RootCauseReasoner().evaluate((_sample_hypothesis(),))
    completed = _build_result(
        config=config,
        overrides={
            PipelineStage.ROOT_CAUSE_REASONING: _completed(
                PipelineStage.ROOT_CAUSE_REASONING, reasoning
            )
        },
    )
    assert completed.reasoning_result == reasoning
    assert completed.root_cause_report is None


def test_result_reporting_prerequisite_and_correspondence() -> None:
    config = PipelineConfig(
        [
            PipelineStage.ROOT_CAUSE_REASONING,
            PipelineStage.ROOT_CAUSE_REPORTING,
        ]
    )
    hypothesis = _sample_hypothesis()
    reasoning = RootCauseReasoner().evaluate((hypothesis,))
    report = RootCauseReporter().generate(reasoning)
    reasoning_stage = _completed(
        PipelineStage.ROOT_CAUSE_REASONING, reasoning
    )
    report_stage = _completed(
        PipelineStage.ROOT_CAUSE_REPORTING, report
    )

    with pytest.raises(
        InvalidAnalysisResultError, match="completed or failed"
    ):
        _build_result(
            config=config,
            overrides={
                PipelineStage.ROOT_CAUSE_REASONING: reasoning_stage,
                PipelineStage.ROOT_CAUSE_REPORTING: _skipped(
                    PipelineStage.ROOT_CAUSE_REPORTING,
                    StageReason.NOT_SELECTED,
                ),
            },
        )
    with pytest.raises(InvalidAnalysisResultError, match="prerequisite"):
        _build_result(
            config=config,
            overrides={
                PipelineStage.ROOT_CAUSE_REASONING: _failed(
                    PipelineStage.ROOT_CAUSE_REASONING
                ),
                PipelineStage.ROOT_CAUSE_REPORTING: report_stage,
            },
        )

    skipped = _build_result(
        config=config,
        overrides={
            PipelineStage.ROOT_CAUSE_REASONING: _skipped(
                PipelineStage.ROOT_CAUSE_REASONING,
                StageReason.NO_HYPOTHESES,
            ),
            PipelineStage.ROOT_CAUSE_REPORTING: _skipped(
                PipelineStage.ROOT_CAUSE_REPORTING,
                StageReason.PREREQUISITE_NOT_COMPLETED,
            ),
        },
    )
    assert skipped.reasoning_result is None
    assert skipped.root_cause_report is None

    complete = _build_result(
        config=config,
        overrides={
            PipelineStage.ROOT_CAUSE_REASONING: reasoning_stage,
            PipelineStage.ROOT_CAUSE_REPORTING: report_stage,
        },
    )
    assert complete.reasoning_result == reasoning
    assert complete.root_cause_report == report
    assert complete.root_cause_report is report_stage.value

    other_hypothesis = _sample_hypothesis("hyp-2")
    other_report = RootCauseReporter().generate(
        RootCauseReasoner().evaluate((other_hypothesis,))
    )
    with pytest.raises(
        InvalidAnalysisResultError, match="hypotheses must match"
    ):
        _build_result(
            config=config,
            overrides={
                PipelineStage.ROOT_CAUSE_REASONING: reasoning_stage,
                PipelineStage.ROOT_CAUSE_REPORTING: _completed(
                    PipelineStage.ROOT_CAUSE_REPORTING, other_report
                ),
            },
        )

    failed_reporting = _build_result(
        config=config,
        overrides={
            PipelineStage.ROOT_CAUSE_REASONING: reasoning_stage,
            PipelineStage.ROOT_CAUSE_REPORTING: _failed(
                PipelineStage.ROOT_CAUSE_REPORTING
            ),
        },
    )
    assert failed_reporting.reasoning_result == reasoning
    assert failed_reporting.root_cause_report is None
    assert failed_reporting.failed_stages == (
        PipelineStage.ROOT_CAUSE_REPORTING,
    )
    assert failed_reporting.has_failures is True


def test_result_rejects_recorded_failure_under_raise_policy() -> None:
    config = PipelineConfig(
        [PipelineStage.RULE_CLASSIFICATION],
        failure_policy=FailurePolicy.RAISE,
    )
    with pytest.raises(InvalidAnalysisResultError, match="failure_policy"):
        _build_result(
            config=config,
            overrides={
                PipelineStage.RULE_CLASSIFICATION: _failed(
                    PipelineStage.RULE_CLASSIFICATION
                )
            },
        )


def test_result_provenance_mismatch_is_rejected() -> None:
    mismatched = replace(_classification(), original_description="other")
    with pytest.raises(InvalidAnalysisResultError, match="original"):
        _build_result(
            config=PipelineConfig([PipelineStage.RULE_CLASSIFICATION]),
            overrides={
                PipelineStage.RULE_CLASSIFICATION: _completed(
                    PipelineStage.RULE_CLASSIFICATION, mismatched
                )
            },
        )


def test_result_properties_span_unavailable_skipped_and_failed() -> None:
    config = PipelineConfig(
        [
            PipelineStage.ML_CLASSIFICATION,
            PipelineStage.ANOMALY_DETECTION,
            PipelineStage.ROOT_CAUSE_REASONING,
            PipelineStage.ROOT_CAUSE_REPORTING,
        ]
    )
    result = _build_result(
        config=config,
        overrides={
            PipelineStage.ML_CLASSIFICATION: _unavailable(
                PipelineStage.ML_CLASSIFICATION,
                StageReason.ENGINE_NOT_CONFIGURED,
            ),
            PipelineStage.ANOMALY_DETECTION: _failed(
                PipelineStage.ANOMALY_DETECTION
            ),
            PipelineStage.ROOT_CAUSE_REASONING: _skipped(
                PipelineStage.ROOT_CAUSE_REASONING,
                StageReason.NO_HYPOTHESES,
            ),
            PipelineStage.ROOT_CAUSE_REPORTING: _skipped(
                PipelineStage.ROOT_CAUSE_REPORTING,
                StageReason.PREREQUISITE_NOT_COMPLETED,
            ),
        },
    )
    assert result.completed_stages == (
        PipelineStage.VALIDATION,
        PipelineStage.PREPROCESSING,
    )
    assert result.unavailable_stages == (
        PipelineStage.ML_CLASSIFICATION,
    )
    assert result.failed_stages == (PipelineStage.ANOMALY_DETECTION,)
    assert result.skipped_stages == (
        PipelineStage.RULE_CLASSIFICATION,
        PipelineStage.ROOT_CAUSE_REASONING,
        PipelineStage.ROOT_CAUSE_REPORTING,
    )
    assert result.has_failures is True
    assert result.ml_prediction is None
    assert result.anomaly_result is None
    assert result.reasoning_result is None
    assert result.root_cause_report is None
