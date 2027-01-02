"""Deterministic orchestration of FUCK's existing failure-analysis engines.

The pipeline coordinates validation, preprocessing, rule classification,
optional ML classification, optional anomaly detection, root-cause reasoning,
and root-cause reporting without reimplementing any engine. Optional engines
must be supplied pre-fitted by the caller; the pipeline never trains or fits
models and never fabricates results for unavailable or skipped stages.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import cast

from ..anomaly import AnomalyDetector
from ..anomaly.errors import (
    AnomalyDependencyError,
    AnomalyModelNotTrainedError,
)
from ..default_rules import DEFAULT_RULES
from ..ml import MLClassifier
from ..ml.errors import MLDependencyError, ModelNotTrainedError
from ..models import FailureRecord
from ..preprocessing import PreprocessingResult, preprocess
from ..root_cause.errors import InvalidReasoningInputError
from ..root_cause.models import RootCauseHypothesis
from ..root_cause.reasoning import RootCauseReasoner
from ..root_cause.reporting import RootCauseReporter
from ..root_cause.results import ReasoningResult
from ..rules import RuleEngine
from ..validation import validate_description
from .config import STAGE_ORDER, PipelineConfig
from .enums import FailurePolicy, PipelineStage, StageReason, StageStatus
from .results import FailureAnalysisResult, StageResult

__all__ = ["FailureAnalysisPipeline"]

_NOT_SELECTED_DETAIL = "Stage is not selected in PipelineConfig."
_DEPENDENCY_ERRORS: tuple[type[Exception], ...] = ()
_INPUT_ERRORS: tuple[type[Exception], ...] = ()


def _error_message(exc: BaseException) -> str:
    message = str(exc).strip()
    return message or type(exc).__name__


def _completed(
    stage: PipelineStage,
    detail: str,
    value: object,
) -> StageResult:
    return StageResult(
        stage=stage,
        status=StageStatus.COMPLETED,
        reason=StageReason.COMPLETED,
        detail=detail,
        value=value,
    )


def _skipped(
    stage: PipelineStage,
    reason: StageReason,
    detail: str,
) -> StageResult:
    return StageResult(
        stage=stage,
        status=StageStatus.SKIPPED,
        reason=reason,
        detail=detail,
    )


def _unavailable(
    stage: PipelineStage,
    reason: StageReason,
    detail: str,
) -> StageResult:
    return StageResult(
        stage=stage,
        status=StageStatus.UNAVAILABLE,
        reason=reason,
        detail=detail,
    )


def _failed(
    stage: PipelineStage,
    label: str,
    exc: BaseException,
) -> StageResult:
    error_type = type(exc).__name__
    error_message = _error_message(exc)
    return StageResult(
        stage=stage,
        status=StageStatus.FAILED,
        reason=StageReason.ENGINE_ERROR,
        detail=(
            f"{label} failed with {error_type}: {error_message}"
        ),
        error_type=error_type,
        error_message=error_message,
    )


def _validate_source(source: str | FailureRecord) -> FailureRecord:
    if isinstance(source, FailureRecord):
        if not isinstance(source.original_description, str):
            raise TypeError(
                "FailureRecord.original_description must be a str, got "
                f"{type(source.original_description).__name__}"
            )
        validated = validate_description(source.validated_description)
        if validated == source.validated_description:
            return source
        return FailureRecord(
            original_description=source.original_description,
            validated_description=validated,
        )
    if isinstance(source, str):
        return FailureRecord.from_description(source)
    raise TypeError(
        "source must be a str or FailureRecord, got "
        f"{type(source).__name__}"
    )


def _materialize_hypotheses(
    hypotheses: Iterable[RootCauseHypothesis],
) -> tuple[RootCauseHypothesis, ...]:
    if isinstance(
        hypotheses,
        (RootCauseHypothesis, str, bytes, bytearray),
    ):
        raise TypeError(
            "hypotheses must be an iterable of RootCauseHypothesis "
            f"instances, not a single {type(hypotheses).__name__}"
        )
    try:
        iterator = iter(hypotheses)
    except TypeError:
        raise TypeError(
            "hypotheses must be an iterable of RootCauseHypothesis "
            f"instances, got {type(hypotheses).__name__}"
        ) from None
    return tuple(iterator)


class FailureAnalysisPipeline:
    """Orchestrates FUCK's existing engines over one failure description.

    Validation and preprocessing always execute first. Optional stages are
    selected in :class:`PipelineConfig` and always run in canonical order:
    rule classification, ML classification, anomaly detection, root-cause
    reasoning, and root-cause reporting. Root-cause hypotheses are supplied
    per call; they are never derived from rule, ML, or anomaly outputs.
    Optional classifiers and detectors are supplied already fitted and are
    never trained or fitted by the pipeline.

    Genuine optional-stage execution errors are recorded as failed stage
    results under :attr:`FailurePolicy.RECORD` so independent stages can still
    complete, or re-raised unchanged under :attr:`FailurePolicy.RAISE`.
    Missing engines, untrained or unfitted engines, and unavailable optional
    dependencies are represented as unavailable stage results rather than
    failures. Invalid source descriptions, preprocessing failures, and
    invalid root-cause hypothesis inputs propagate their existing exception
    types unchanged.

    Args:
        config: Immutable pipeline configuration; defaults to deterministic
            rule classification only.
        rule_engine: Immutable rule engine to use; defaults to
            ``RuleEngine(DEFAULT_RULES)``.
        ml_classifier: Optional trained :class:`fuckkit.ml.MLClassifier`.
        anomaly_detector: Optional fitted
            :class:`fuckkit.anomaly.AnomalyDetector`.

    Raises:
        TypeError: If any supplied argument has an unsupported type.
    """

    __slots__ = (
        "_anomaly_detector",
        "_config",
        "_ml_classifier",
        "_reasoner",
        "_reporter",
        "_rule_engine",
    )

    def __init__(
        self,
        config: PipelineConfig | None = None,
        *,
        rule_engine: RuleEngine | None = None,
        ml_classifier: MLClassifier | None = None,
        anomaly_detector: AnomalyDetector | None = None,
    ) -> None:
        if config is None:
            config = PipelineConfig()
        if not isinstance(config, PipelineConfig):
            raise TypeError(
                "config must be a PipelineConfig or None, got "
                f"{type(config).__name__}"
            )
        if rule_engine is None:
            rule_engine = RuleEngine(DEFAULT_RULES)
        if not isinstance(rule_engine, RuleEngine):
            raise TypeError(
                "rule_engine must be a RuleEngine or None, got "
                f"{type(rule_engine).__name__}"
            )
        if ml_classifier is not None and not isinstance(
            ml_classifier, MLClassifier
        ):
            raise TypeError(
                "ml_classifier must be an MLClassifier or None, got "
                f"{type(ml_classifier).__name__}"
            )
        if anomaly_detector is not None and not isinstance(
            anomaly_detector, AnomalyDetector
        ):
            raise TypeError(
                "anomaly_detector must be an AnomalyDetector or None, got "
                f"{type(anomaly_detector).__name__}"
            )

        self._config = config
        self._rule_engine = rule_engine
        self._ml_classifier = ml_classifier
        self._anomaly_detector = anomaly_detector
        self._reasoner = RootCauseReasoner()
        self._reporter = RootCauseReporter()

    @property
    def config(self) -> PipelineConfig:
        """The immutable configuration used by this pipeline."""
        return self._config

    @property
    def rule_engine(self) -> RuleEngine:
        """The rule engine used for rule classification."""
        return self._rule_engine

    @property
    def ml_classifier(self) -> MLClassifier | None:
        """The optional supplied ML classifier, if any."""
        return self._ml_classifier

    @property
    def anomaly_detector(self) -> AnomalyDetector | None:
        """The optional supplied anomaly detector, if any."""
        return self._anomaly_detector

    def _execute(
        self,
        stage: PipelineStage,
        label: str,
        operation: Callable[[], object],
        *,
        completed_detail: str,
        dependency_errors: tuple[type[Exception], ...] = _DEPENDENCY_ERRORS,
        not_ready_errors: tuple[type[Exception], ...] = _DEPENDENCY_ERRORS,
        input_errors: tuple[type[Exception], ...] = _INPUT_ERRORS,
        readiness_check: Callable[[], bool] | None = None,
        not_ready_detail: str | None = None,
    ) -> StageResult:
        try:
            if readiness_check is not None and not readiness_check():
                return _unavailable(
                    stage,
                    StageReason.ENGINE_NOT_READY,
                    not_ready_detail
                    or f"{label} engine is not ready.",
                )
            value = operation()
        except input_errors:
            raise
        except dependency_errors as exc:
            return _unavailable(
                stage,
                StageReason.DEPENDENCY_UNAVAILABLE,
                (
                    f"Optional dependencies are unavailable for {label}: "
                    f"{type(exc).__name__}: {_error_message(exc)}"
                ),
            )
        except not_ready_errors as exc:
            return _unavailable(
                stage,
                StageReason.ENGINE_NOT_READY,
                (
                    f"{label} engine is not ready: "
                    f"{type(exc).__name__}: {_error_message(exc)}"
                ),
            )
        except Exception as exc:
            if self._config.failure_policy is FailurePolicy.RAISE:
                raise
            return _failed(stage, label, exc)
        return _completed(stage, completed_detail, value)

    def _rule_stage(
        self,
        preprocessing_result: PreprocessingResult,
    ) -> StageResult:
        stage = PipelineStage.RULE_CLASSIFICATION
        if not self._config.includes(stage):
            return _skipped(
                stage, StageReason.NOT_SELECTED, _NOT_SELECTED_DETAIL
            )
        return self._execute(
            stage,
            "rule classification",
            lambda: self._rule_engine.evaluate(preprocessing_result),
            completed_detail="Deterministic rule classification completed.",
        )

    def _ml_stage(self, record: FailureRecord) -> StageResult:
        stage = PipelineStage.ML_CLASSIFICATION
        if not self._config.includes(stage):
            return _skipped(
                stage, StageReason.NOT_SELECTED, _NOT_SELECTED_DETAIL
            )
        classifier = self._ml_classifier
        if classifier is None:
            return _unavailable(
                stage,
                StageReason.ENGINE_NOT_CONFIGURED,
                "No MLClassifier was supplied; no ML prediction was produced.",
            )
        return self._execute(
            stage,
            "ML classification",
            lambda: classifier.predict(record),
            completed_detail="Supervised ML classification completed.",
            dependency_errors=(MLDependencyError,),
            not_ready_errors=(ModelNotTrainedError,),
            readiness_check=lambda: classifier.is_trained,
            not_ready_detail=(
                "The supplied MLClassifier is not trained; the pipeline "
                "does not train models."
            ),
        )

    def _anomaly_stage(self, record: FailureRecord) -> StageResult:
        stage = PipelineStage.ANOMALY_DETECTION
        if not self._config.includes(stage):
            return _skipped(
                stage, StageReason.NOT_SELECTED, _NOT_SELECTED_DETAIL
            )
        detector = self._anomaly_detector
        if detector is None:
            return _unavailable(
                stage,
                StageReason.ENGINE_NOT_CONFIGURED,
                (
                    "No AnomalyDetector was supplied; no anomaly result was "
                    "produced."
                ),
            )
        return self._execute(
            stage,
            "anomaly detection",
            lambda: detector.predict(record),
            completed_detail="Unsupervised anomaly detection completed.",
            dependency_errors=(AnomalyDependencyError,),
            not_ready_errors=(AnomalyModelNotTrainedError,),
            readiness_check=lambda: detector.is_trained,
            not_ready_detail=(
                "The supplied AnomalyDetector is not fitted; the pipeline "
                "does not fit detectors."
            ),
        )

    def _reasoning_stage(
        self,
        hypotheses: Iterable[RootCauseHypothesis],
    ) -> StageResult:
        stage = PipelineStage.ROOT_CAUSE_REASONING
        if not self._config.includes(stage):
            return _skipped(
                stage, StageReason.NOT_SELECTED, _NOT_SELECTED_DETAIL
            )
        hypothesis_tuple = _materialize_hypotheses(hypotheses)
        if not hypothesis_tuple:
            return _skipped(
                stage,
                StageReason.NO_HYPOTHESES,
                (
                    "No root-cause hypotheses were supplied; root-cause "
                    "reasoning was not executed."
                ),
            )
        return self._execute(
            stage,
            "root-cause reasoning",
            lambda: self._reasoner.evaluate(hypothesis_tuple),
            completed_detail="Root-cause reasoning completed.",
            input_errors=(TypeError, InvalidReasoningInputError),
        )

    def _reporting_stage(
        self,
        reasoning_stage: StageResult,
    ) -> StageResult:
        stage = PipelineStage.ROOT_CAUSE_REPORTING
        if not self._config.includes(stage):
            return _skipped(
                stage, StageReason.NOT_SELECTED, _NOT_SELECTED_DETAIL
            )
        if reasoning_stage.status is not StageStatus.COMPLETED:
            return _skipped(
                stage,
                StageReason.PREREQUISITE_NOT_COMPLETED,
                (
                    "Root-cause reporting requires completed root-cause "
                    "reasoning; reasoning ended with status "
                    f"{reasoning_stage.status.value!r} and reason "
                    f"{reasoning_stage.reason.value!r}."
                ),
            )
        reasoning = cast(ReasoningResult, reasoning_stage.value)
        return self._execute(
            stage,
            "root-cause reporting",
            lambda: self._reporter.generate(reasoning),
            completed_detail="Root-cause reporting completed.",
        )

    def analyze(
        self,
        source: str | FailureRecord,
        *,
        hypotheses: Iterable[RootCauseHypothesis] = (),
    ) -> FailureAnalysisResult:
        """Run the configured pipeline for one failure description.

        Args:
            source: Raw failure description string or validated
                :class:`fuckkit.models.FailureRecord`. Invalid input raises
                the existing validation or type exceptions.
            hypotheses: Iterable of caller-supplied root-cause hypotheses,
                used only when root-cause reasoning is selected. They are
                never inferred from classification or anomaly outputs.

        Returns:
            An immutable :class:`FailureAnalysisResult` with one explicit
            stage result per pipeline stage.

        Raises:
            TypeError: If ``source`` is neither a string nor a
                ``FailureRecord``, if ``hypotheses`` is not an iterable of
                hypotheses when root-cause reasoning is selected, or if a
                root-cause input entry is invalid.
            DescriptionValidationError: If the source description fails
                validation.
            Exception: Under :attr:`FailurePolicy.RAISE`, the original
                exception from any failed optional stage is re-raised.
        """
        record = _validate_source(source)
        validation_stage = _completed(
            PipelineStage.VALIDATION,
            "Input validated into a FailureRecord.",
            record,
        )

        preprocessing_result = preprocess(record)
        preprocessing_stage = _completed(
            PipelineStage.PREPROCESSING,
            (
                "Description preprocessed into normalized text, tokens, and "
                "keywords."
            ),
            preprocessing_result,
        )

        rule_stage = self._rule_stage(preprocessing_result)
        ml_stage = self._ml_stage(record)
        anomaly_stage = self._anomaly_stage(record)
        reasoning_stage = self._reasoning_stage(hypotheses)
        reporting_stage = self._reporting_stage(reasoning_stage)

        stage_map = {
            PipelineStage.VALIDATION: validation_stage,
            PipelineStage.PREPROCESSING: preprocessing_stage,
            PipelineStage.RULE_CLASSIFICATION: rule_stage,
            PipelineStage.ML_CLASSIFICATION: ml_stage,
            PipelineStage.ANOMALY_DETECTION: anomaly_stage,
            PipelineStage.ROOT_CAUSE_REASONING: reasoning_stage,
            PipelineStage.ROOT_CAUSE_REPORTING: reporting_stage,
        }
        return FailureAnalysisResult(
            config=self._config,
            stages=tuple(stage_map[stage] for stage in STAGE_ORDER),
        )
