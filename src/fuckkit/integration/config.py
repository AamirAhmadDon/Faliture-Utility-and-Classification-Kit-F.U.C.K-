"""Validated configuration for the failure-analysis orchestration pipeline."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Final

from .enums import FailurePolicy, PipelineStage
from .errors import IntegrationConfigurationError

__all__ = [
    "DEFAULT_PIPELINE_STAGES",
    "OPTIONAL_STAGES",
    "PipelineConfig",
    "STAGE_ORDER",
]

STAGE_ORDER: Final[tuple[PipelineStage, ...]] = tuple(PipelineStage)
"""Canonical execution and report order for all pipeline stages."""

CORE_STAGES: Final[frozenset[PipelineStage]] = frozenset(
    {
        PipelineStage.VALIDATION,
        PipelineStage.PREPROCESSING,
    }
)
"""Stages that always execute and cannot be selected in configuration."""

OPTIONAL_STAGES: Final[frozenset[PipelineStage]] = frozenset(
    stage for stage in STAGE_ORDER if stage not in CORE_STAGES
)
"""Stages that may be selected through :class:`PipelineConfig`."""

DEFAULT_PIPELINE_STAGES: Final[frozenset[PipelineStage]] = frozenset(
    {PipelineStage.RULE_CLASSIFICATION}
)
"""Default optional stage selection: deterministic rule classification only."""


def _normalize_stages(
    stages: Iterable[PipelineStage] | None,
) -> frozenset[PipelineStage]:
    if stages is None:
        return DEFAULT_PIPELINE_STAGES
    if isinstance(stages, (str, bytes, bytearray, PipelineStage)):
        raise TypeError(
            "stages must be an iterable of PipelineStage instances, not a "
            f"single {type(stages).__name__}"
        )
    try:
        iterator = iter(stages)
    except TypeError:
        raise TypeError(
            "stages must be an iterable of PipelineStage instances, got "
            f"{type(stages).__name__}"
        ) from None

    selected: set[PipelineStage] = set()
    for stage in iterator:
        if not isinstance(stage, PipelineStage):
            raise TypeError(
                "stages must contain only PipelineStage instances, got "
                f"{type(stage).__name__}"
            )
        selected.add(stage)
    return frozenset(selected)


@dataclass(frozen=True, slots=True, init=False)
class PipelineConfig:
    """Immutable validated configuration for failure-analysis orchestration.

    ``stages`` selects optional analysis stages. Validation and preprocessing
    always execute and must not be listed. Stage execution always follows the
    canonical order defined by :class:`PipelineStage`. ``failure_policy``
    controls whether genuine optional-stage execution errors are recorded in
    the final result or re-raised unchanged.

    Attributes:
        stages: Immutable set of selected optional stages. Defaults to
            deterministic rule classification only.
        failure_policy: How optional-stage execution errors are handled.
            Defaults to recording them in the affected stage result.
    """

    stages: frozenset[PipelineStage]
    failure_policy: FailurePolicy

    def __init__(
        self,
        stages: Iterable[PipelineStage] | None = None,
        *,
        failure_policy: FailurePolicy = FailurePolicy.RECORD,
    ) -> None:
        normalized = _normalize_stages(stages)
        if not isinstance(failure_policy, FailurePolicy):
            raise TypeError(
                "failure_policy must be a FailurePolicy, got "
                f"{type(failure_policy).__name__}"
            )

        core_selected = normalized & CORE_STAGES
        if core_selected:
            names = ", ".join(
                stage.value
                for stage in STAGE_ORDER
                if stage in core_selected
            )
            raise IntegrationConfigurationError(
                "validation and preprocessing always execute and must not be "
                f"listed in stages: {names}"
            )

        if (
            PipelineStage.ROOT_CAUSE_REPORTING in normalized
            and PipelineStage.ROOT_CAUSE_REASONING not in normalized
        ):
            raise IntegrationConfigurationError(
                "root_cause_reporting requires root_cause_reasoning to be "
                "selected"
            )

        object.__setattr__(self, "stages", normalized)
        object.__setattr__(self, "failure_policy", failure_policy)

    def includes(self, stage: PipelineStage) -> bool:
        """Return whether an optional stage is selected.

        Raises:
            TypeError: If ``stage`` is not a :class:`PipelineStage`.
        """
        if not isinstance(stage, PipelineStage):
            raise TypeError(
                "stage must be a PipelineStage, got "
                f"{type(stage).__name__}"
            )
        return stage in self.stages
