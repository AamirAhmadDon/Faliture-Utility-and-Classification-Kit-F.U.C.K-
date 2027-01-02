"""Integration foundation and orchestration for FUCK™.

The integration package coordinates the existing validation, preprocessing,
rule-classification, optional ML-classification, optional anomaly-detection,
root-cause reasoning, and root-cause reporting engines through one immutable
deterministic pipeline. It does not reimplement engine behavior, train or fit
models, derive causal evidence from classification or anomaly outputs, or
fabricate results for skipped or unavailable stages.

Importing this package never imports NumPy, SciPy, or scikit-learn. Optional
ML and anomaly dependencies are loaded only by the existing engines when a
configured stage actually executes.
"""

from __future__ import annotations

from .config import (
    DEFAULT_PIPELINE_STAGES,
    OPTIONAL_STAGES,
    STAGE_ORDER,
    PipelineConfig,
)
from .enums import (
    FailurePolicy,
    PipelineStage,
    StageReason,
    StageStatus,
)
from .errors import (
    IntegrationConfigurationError,
    IntegrationError,
    InvalidAnalysisResultError,
    InvalidStageResultError,
)
from .pipeline import FailureAnalysisPipeline
from .results import FailureAnalysisResult, StageResult

__all__ = [
    "DEFAULT_PIPELINE_STAGES",
    "FailureAnalysisPipeline",
    "FailureAnalysisResult",
    "FailurePolicy",
    "IntegrationConfigurationError",
    "IntegrationError",
    "InvalidAnalysisResultError",
    "InvalidStageResultError",
    "OPTIONAL_STAGES",
    "PipelineConfig",
    "PipelineStage",
    "STAGE_ORDER",
    "StageReason",
    "StageResult",
    "StageStatus",
]
