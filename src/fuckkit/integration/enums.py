"""Enumerations for the integration and orchestration layer."""

from __future__ import annotations

from enum import StrEnum

__all__ = [
    "FailurePolicy",
    "PipelineStage",
    "StageReason",
    "StageStatus",
]


class PipelineStage(StrEnum):
    """Canonical stages of the failure-analysis pipeline.

    ``VALIDATION`` and ``PREPROCESSING`` are core stages that always execute
    before any optional analysis stage. The remaining stages are optionally
    selected through :class:`fuckkit.integration.PipelineConfig`.
    """

    VALIDATION = "validation"
    PREPROCESSING = "preprocessing"
    RULE_CLASSIFICATION = "rule_classification"
    ML_CLASSIFICATION = "ml_classification"
    ANOMALY_DETECTION = "anomaly_detection"
    ROOT_CAUSE_REASONING = "root_cause_reasoning"
    ROOT_CAUSE_REPORTING = "root_cause_reporting"


class FailurePolicy(StrEnum):
    """How the pipeline handles genuine optional-stage execution errors.

    ``RECORD`` captures the exception type and message in a failed stage
    result so independent stages can still complete. ``RAISE`` re-raises the
    original engine exception unchanged. Missing engines, untrained or
    unfitted engines, and unavailable optional dependencies are represented as
    unavailable stages rather than failures under either policy.
    """

    RECORD = "record"
    RAISE = "raise"


class StageStatus(StrEnum):
    """Outcome of one pipeline stage.

    ``COMPLETED`` means the stage ran and produced its native engine value.
    ``SKIPPED`` means the stage was not selected or had no applicable work.
    ``UNAVAILABLE`` means a selected optional engine could not run because it
    was not supplied, was not ready, or its optional dependencies were missing.
    ``FAILED`` means a selected engine raised an execution exception, which is
    either recorded or re-raised according to :class:`FailurePolicy`.
    """

    COMPLETED = "completed"
    SKIPPED = "skipped"
    UNAVAILABLE = "unavailable"
    FAILED = "failed"


class StageReason(StrEnum):
    """Machine-readable explanation for a stage status."""

    COMPLETED = "completed"
    NOT_SELECTED = "not_selected"
    NO_HYPOTHESES = "no_hypotheses"
    PREREQUISITE_NOT_COMPLETED = "prerequisite_not_completed"
    ENGINE_NOT_CONFIGURED = "engine_not_configured"
    ENGINE_NOT_READY = "engine_not_ready"
    DEPENDENCY_UNAVAILABLE = "dependency_unavailable"
    ENGINE_ERROR = "engine_error"
