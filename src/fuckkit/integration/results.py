"""Immutable, validated stage and integrated analysis results.

The integration layer preserves the original native outputs of every engine
without copying or reinterpreting them. Stage results explicitly distinguish
completed execution, expected skips, unavailable optional engines, and genuine
engine failures. Integrated results validate stage ordering, configuration
consistency, and cross-stage provenance.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import cast

from ..anomaly.results import AnomalyResult
from ..ml.results import PredictionResult
from ..models import ClassificationResult, FailureRecord
from ..preprocessing import PreprocessingResult, preprocess
from ..root_cause.reports import RootCauseReport
from ..root_cause.results import ReasoningResult
from ..validation import DescriptionValidationError, validate_description
from .config import STAGE_ORDER, PipelineConfig
from .enums import FailurePolicy, PipelineStage, StageReason, StageStatus
from .errors import InvalidAnalysisResultError, InvalidStageResultError

__all__ = [
    "FailureAnalysisResult",
    "StageResult",
]

_STAGE_INDEX: dict[PipelineStage, int] = {
    stage: index for index, stage in enumerate(STAGE_ORDER)
}

_EXPECTED_VALUE_TYPES: dict[PipelineStage, type] = {
    PipelineStage.VALIDATION: FailureRecord,
    PipelineStage.PREPROCESSING: PreprocessingResult,
    PipelineStage.RULE_CLASSIFICATION: ClassificationResult,
    PipelineStage.ML_CLASSIFICATION: PredictionResult,
    PipelineStage.ANOMALY_DETECTION: AnomalyResult,
    PipelineStage.ROOT_CAUSE_REASONING: ReasoningResult,
    PipelineStage.ROOT_CAUSE_REPORTING: RootCauseReport,
}

_SKIP_REASONS: frozenset[StageReason] = frozenset(
    {
        StageReason.NOT_SELECTED,
        StageReason.NO_HYPOTHESES,
        StageReason.PREREQUISITE_NOT_COMPLETED,
    }
)
_UNAVAILABLE_REASONS: frozenset[StageReason] = frozenset(
    {
        StageReason.ENGINE_NOT_CONFIGURED,
        StageReason.ENGINE_NOT_READY,
        StageReason.DEPENDENCY_UNAVAILABLE,
    }
)


def _require_optional_text(
    value: object,
    field_name: str,
) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise TypeError(
            f"{field_name} must be a str or None, got "
            f"{type(value).__name__}"
        )
    stripped = value.strip()
    if not stripped:
        raise InvalidStageResultError(f"{field_name} must not be empty")
    return stripped


@dataclass(frozen=True, slots=True)
class StageResult:
    """Immutable outcome of one pipeline stage.

    A completed stage carries its original native engine value
    (``FailureRecord``, ``PreprocessingResult``, ``ClassificationResult``,
    ``PredictionResult``, ``AnomalyResult``, ``ReasoningResult``, or
    ``RootCauseReport``). Skipped, unavailable, and failed stages never carry
    a fabricated value. Failed stages additionally record the exception type
    and message; the exception object itself is not retained.

    Attributes:
        stage: Pipeline stage this result belongs to.
        status: Completed, skipped, unavailable, or failed outcome.
        reason: Machine-readable reason consistent with ``status``.
        detail: Deterministic human-readable explanation of the outcome.
        value: Native engine output for completed stages, otherwise ``None``.
        error_type: Exception class name for failed stages, otherwise ``None``.
        error_message: Exception message for failed stages, otherwise ``None``.
    """

    stage: PipelineStage
    status: StageStatus
    reason: StageReason
    detail: str
    value: object | None = None
    error_type: str | None = None
    error_message: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.stage, PipelineStage):
            raise TypeError(
                "stage must be a PipelineStage, got "
                f"{type(self.stage).__name__}"
            )
        if not isinstance(self.status, StageStatus):
            raise TypeError(
                "status must be a StageStatus, got "
                f"{type(self.status).__name__}"
            )
        if not isinstance(self.reason, StageReason):
            raise TypeError(
                "reason must be a StageReason, got "
                f"{type(self.reason).__name__}"
            )
        if not isinstance(self.detail, str):
            raise TypeError(
                "detail must be a str, got "
                f"{type(self.detail).__name__}"
            )
        detail = self.detail.strip()
        if not detail:
            raise InvalidStageResultError("detail must not be empty")
        object.__setattr__(self, "detail", detail)

        error_type = _require_optional_text(self.error_type, "error_type")
        error_message = _require_optional_text(
            self.error_message, "error_message"
        )
        object.__setattr__(self, "error_type", error_type)
        object.__setattr__(self, "error_message", error_message)

        if self.status is StageStatus.COMPLETED:
            if self.reason is not StageReason.COMPLETED:
                raise InvalidStageResultError(
                    "completed stage result must use reason 'completed'"
                )
            if self.value is None:
                raise InvalidStageResultError(
                    "completed stage result must carry a value"
                )
            expected_type = _EXPECTED_VALUE_TYPES[self.stage]
            if not isinstance(self.value, expected_type):
                raise InvalidStageResultError(
                    f"completed stage {self.stage.value!r} must carry a "
                    f"{expected_type.__name__} value, got "
                    f"{type(self.value).__name__}"
                )
            if error_type is not None or error_message is not None:
                raise InvalidStageResultError(
                    "completed stage result must not carry error details"
                )
            return

        if self.value is not None:
            raise InvalidStageResultError(
                f"{self.status.value} stage result must not carry a value"
            )

        if self.status is StageStatus.SKIPPED:
            if self.reason not in _SKIP_REASONS:
                raise InvalidStageResultError(
                    f"skipped stage result cannot use reason "
                    f"{self.reason.value!r}"
                )
            if error_type is not None or error_message is not None:
                raise InvalidStageResultError(
                    "skipped stage result must not carry error details"
                )
            return

        if self.status is StageStatus.UNAVAILABLE:
            if self.reason not in _UNAVAILABLE_REASONS:
                raise InvalidStageResultError(
                    f"unavailable stage result cannot use reason "
                    f"{self.reason.value!r}"
                )
            if error_type is not None or error_message is not None:
                raise InvalidStageResultError(
                    "unavailable stage result must not carry error details"
                )
            return

        if self.reason is not StageReason.ENGINE_ERROR:
            raise InvalidStageResultError(
                "failed stage result must use reason 'engine_error'"
            )
        if error_type is None or error_message is None:
            raise InvalidStageResultError(
                "failed stage result must carry error_type and error_message"
            )


@dataclass(frozen=True, slots=True)
class FailureAnalysisResult:
    """Immutable integrated result of one failure-analysis pipeline run.

    The result always contains exactly one :class:`StageResult` for every
    :class:`PipelineStage` in canonical order, including skipped stages, so a
    missing stage is distinguishable from a skipped stage. Original engine
    outputs remain available through the stage results and typed properties
    without being recalculated or reinterpreted.

    Attributes:
        config: Configuration used for the pipeline run.
        stages: Stage results in canonical pipeline order.
    """

    config: PipelineConfig
    stages: tuple[StageResult, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.config, PipelineConfig):
            raise TypeError(
                "config must be a PipelineConfig, got "
                f"{type(self.config).__name__}"
            )
        if not isinstance(self.stages, tuple) or not all(
            isinstance(result, StageResult) for result in self.stages
        ):
            raise TypeError("stages must be a tuple of StageResult instances")
        if tuple(result.stage for result in self.stages) != STAGE_ORDER:
            raise InvalidAnalysisResultError(
                "stages must contain exactly one StageResult per pipeline "
                "stage in canonical pipeline order"
            )

        by_stage = {result.stage: result for result in self.stages}
        validation_stage = by_stage[PipelineStage.VALIDATION]
        preprocessing_stage = by_stage[PipelineStage.PREPROCESSING]
        if validation_stage.status is not StageStatus.COMPLETED:
            raise InvalidAnalysisResultError(
                "validation stage must be completed in every analysis result"
            )
        if preprocessing_stage.status is not StageStatus.COMPLETED:
            raise InvalidAnalysisResultError(
                "preprocessing stage must be completed in every analysis "
                "result"
            )

        record = cast(FailureRecord, validation_stage.value)
        if not isinstance(record.original_description, str):
            raise InvalidAnalysisResultError(
                "validation stage record original_description must be a str"
            )
        if not isinstance(record.validated_description, str):
            raise InvalidAnalysisResultError(
                "validation stage record validated_description must be a str"
            )
        try:
            canonical_validated = validate_description(
                record.validated_description
            )
        except (TypeError, DescriptionValidationError) as exc:
            raise InvalidAnalysisResultError(
                "validation stage record must contain a valid validated "
                f"description: {exc}"
            ) from exc
        if canonical_validated != record.validated_description:
            raise InvalidAnalysisResultError(
                "validation stage record validated_description must already "
                "be normalized"
            )

        preprocessing_result = cast(
            PreprocessingResult, preprocessing_stage.value
        )
        if (
            preprocessing_result.original_description
            != record.original_description
            or preprocessing_result.validated_description
            != record.validated_description
        ):
            raise InvalidAnalysisResultError(
                "preprocessing result must correspond to the validated "
                "FailureRecord"
            )
        if preprocessing_result != preprocess(record):
            raise InvalidAnalysisResultError(
                "preprocessing result must match deterministic preprocessing "
                "of the validated FailureRecord"
            )

        self._validate_optional_stage_statuses(by_stage)
        self._validate_provenance(by_stage, record)
        self._validate_root_cause_correspondence(by_stage)

    def _validate_optional_stage_statuses(
        self,
        by_stage: dict[PipelineStage, StageResult],
    ) -> None:
        for result in self.stages:
            stage = result.stage
            if stage in (
                PipelineStage.VALIDATION,
                PipelineStage.PREPROCESSING,
            ):
                continue

            selected = self.config.includes(stage)
            if not selected:
                if (
                    result.status is not StageStatus.SKIPPED
                    or result.reason is not StageReason.NOT_SELECTED
                ):
                    raise InvalidAnalysisResultError(
                        f"unselected stage {stage.value!r} must be skipped "
                        "with reason 'not_selected'"
                    )
                continue

            if (
                self.config.failure_policy is FailurePolicy.RAISE
                and result.status is StageStatus.FAILED
            ):
                raise InvalidAnalysisResultError(
                    "a failed stage cannot be recorded when failure_policy "
                    "is 'raise'"
                )

            if stage is PipelineStage.RULE_CLASSIFICATION:
                if result.status not in (
                    StageStatus.COMPLETED,
                    StageStatus.FAILED,
                ):
                    raise InvalidAnalysisResultError(
                        "selected rule classification must be completed or "
                        "failed"
                    )
            elif stage in (
                PipelineStage.ML_CLASSIFICATION,
                PipelineStage.ANOMALY_DETECTION,
            ):
                if result.status is StageStatus.SKIPPED:
                    raise InvalidAnalysisResultError(
                        f"selected stage {stage.value!r} must not be skipped "
                        "as not selected"
                    )
            elif stage is PipelineStage.ROOT_CAUSE_REASONING:
                if result.status is StageStatus.UNAVAILABLE:
                    raise InvalidAnalysisResultError(
                        "root-cause reasoning does not use optional "
                        "dependencies and cannot be unavailable"
                    )
                if (
                    result.status is StageStatus.SKIPPED
                    and result.reason is not StageReason.NO_HYPOTHESES
                ):
                    raise InvalidAnalysisResultError(
                        "skipped root-cause reasoning must use reason "
                        "'no_hypotheses'"
                    )
                if result.status is StageStatus.COMPLETED:
                    reasoning = cast(ReasoningResult, result.value)
                    if reasoning.hypothesis_count == 0:
                        raise InvalidAnalysisResultError(
                            "completed root-cause reasoning must assess at "
                            "least one hypothesis; an empty hypothesis input "
                            "must be skipped with reason 'no_hypotheses'"
                        )
            elif stage is PipelineStage.ROOT_CAUSE_REPORTING:
                reasoning_stage = by_stage[
                    PipelineStage.ROOT_CAUSE_REASONING
                ]
                if reasoning_stage.status is StageStatus.COMPLETED:
                    if result.status not in (
                        StageStatus.COMPLETED,
                        StageStatus.FAILED,
                    ):
                        raise InvalidAnalysisResultError(
                            "selected root-cause reporting must be completed "
                            "or failed when reasoning completed"
                        )
                elif (
                    result.status is not StageStatus.SKIPPED
                    or result.reason
                    is not StageReason.PREREQUISITE_NOT_COMPLETED
                ):
                    raise InvalidAnalysisResultError(
                        "root-cause reporting must be skipped with reason "
                        "'prerequisite_not_completed' when reasoning did "
                        "not complete"
                    )

    def _validate_provenance(
        self,
        by_stage: dict[PipelineStage, StageResult],
        record: FailureRecord,
    ) -> None:
        for stage in (
            PipelineStage.RULE_CLASSIFICATION,
            PipelineStage.ML_CLASSIFICATION,
            PipelineStage.ANOMALY_DETECTION,
        ):
            result = by_stage[stage]
            if result.status is StageStatus.COMPLETED:
                native = cast(
                    ClassificationResult
                    | PredictionResult
                    | AnomalyResult,
                    result.value,
                )
                if native.original_description != record.original_description:
                    raise InvalidAnalysisResultError(
                        f"completed stage {stage.value!r} output must "
                        "preserve the validated FailureRecord's original "
                        "description"
                    )

    def _validate_root_cause_correspondence(
        self,
        by_stage: dict[PipelineStage, StageResult],
    ) -> None:
        reasoning_stage = by_stage[PipelineStage.ROOT_CAUSE_REASONING]
        reporting_stage = by_stage[PipelineStage.ROOT_CAUSE_REPORTING]
        if (
            reasoning_stage.status is not StageStatus.COMPLETED
            or reporting_stage.status is not StageStatus.COMPLETED
        ):
            return

        reasoning = cast(ReasoningResult, reasoning_stage.value)
        report = cast(RootCauseReport, reporting_stage.value)
        expected_ids = tuple(
            assessment.hypothesis_id
            for assessment in reasoning.assessments
        )
        if report.methodology != reasoning.methodology:
            raise InvalidAnalysisResultError(
                "root-cause report methodology must match the reasoning "
                "result"
            )
        if report.hypothesis_ids != expected_ids:
            raise InvalidAnalysisResultError(
                "root-cause report hypotheses must match the reasoning "
                "assessments"
            )
        if (
            tuple(
                explanation.assessment
                for explanation in report.explanations
            )
            != reasoning.assessments
        ):
            raise InvalidAnalysisResultError(
                "root-cause report explanations must preserve the reasoning "
                "assessments"
            )
        if report.ranking_explanation.rankings != reasoning.rankings:
            raise InvalidAnalysisResultError(
                "root-cause report rankings must match the reasoning result"
            )
        if (
            report.ranking_status is not reasoning.ranking_status
            or report.leader_ids != reasoning.leader_ids
        ):
            raise InvalidAnalysisResultError(
                "root-cause report ranking outcome must match the reasoning "
                "result"
            )

    def stage_for(self, stage: PipelineStage) -> StageResult:
        """Return the stage result for ``stage``.

        Raises:
            TypeError: If ``stage`` is not a :class:`PipelineStage`.
        """
        if not isinstance(stage, PipelineStage):
            raise TypeError(
                "stage must be a PipelineStage, got "
                f"{type(stage).__name__}"
            )
        return self.stages[_STAGE_INDEX[stage]]

    @property
    def failure_record(self) -> FailureRecord:
        """Validated ``FailureRecord`` produced by the validation stage."""
        return cast(
            FailureRecord,
            self.stage_for(PipelineStage.VALIDATION).value,
        )

    @property
    def preprocessing_result(self) -> PreprocessingResult:
        """``PreprocessingResult`` produced by the preprocessing stage."""
        return cast(
            PreprocessingResult,
            self.stage_for(PipelineStage.PREPROCESSING).value,
        )

    def _completed_value(self, stage: PipelineStage) -> object | None:
        result = self.stage_for(stage)
        if result.status is StageStatus.COMPLETED:
            return result.value
        return None

    @property
    def classification_result(self) -> ClassificationResult | None:
        """Rule classification output, or ``None`` if not completed."""
        return cast(
            ClassificationResult | None,
            self._completed_value(PipelineStage.RULE_CLASSIFICATION),
        )

    @property
    def ml_prediction(self) -> PredictionResult | None:
        """ML prediction output, or ``None`` if not completed."""
        return cast(
            PredictionResult | None,
            self._completed_value(PipelineStage.ML_CLASSIFICATION),
        )

    @property
    def anomaly_result(self) -> AnomalyResult | None:
        """Anomaly detection output, or ``None`` if not completed."""
        return cast(
            AnomalyResult | None,
            self._completed_value(PipelineStage.ANOMALY_DETECTION),
        )

    @property
    def reasoning_result(self) -> ReasoningResult | None:
        """Root-cause reasoning output, or ``None`` if not completed."""
        return cast(
            ReasoningResult | None,
            self._completed_value(PipelineStage.ROOT_CAUSE_REASONING),
        )

    @property
    def root_cause_report(self) -> RootCauseReport | None:
        """Root-cause report output, or ``None`` if not completed."""
        return cast(
            RootCauseReport | None,
            self._completed_value(PipelineStage.ROOT_CAUSE_REPORTING),
        )

    @property
    def completed_stages(self) -> tuple[PipelineStage, ...]:
        """Stages whose status is completed, in canonical order."""
        return tuple(
            result.stage
            for result in self.stages
            if result.status is StageStatus.COMPLETED
        )

    @property
    def skipped_stages(self) -> tuple[PipelineStage, ...]:
        """Stages whose status is skipped, in canonical order."""
        return tuple(
            result.stage
            for result in self.stages
            if result.status is StageStatus.SKIPPED
        )

    @property
    def unavailable_stages(self) -> tuple[PipelineStage, ...]:
        """Stages whose status is unavailable, in canonical order."""
        return tuple(
            result.stage
            for result in self.stages
            if result.status is StageStatus.UNAVAILABLE
        )

    @property
    def failed_stages(self) -> tuple[PipelineStage, ...]:
        """Stages whose status is failed, in canonical order."""
        return tuple(
            result.stage
            for result in self.stages
            if result.status is StageStatus.FAILED
        )

    @property
    def has_failures(self) -> bool:
        """Whether any stage recorded a genuine execution failure."""
        return any(
            result.status is StageStatus.FAILED for result in self.stages
        )
