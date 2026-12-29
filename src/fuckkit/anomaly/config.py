"""Validated configuration for the unsupervised anomaly detector."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Final

from .errors import AnomalyConfigurationError

__all__ = [
    "DEFAULT_ANOMALY_RANDOM_STATE",
    "AnomalyModelConfig",
]

DEFAULT_ANOMALY_RANDOM_STATE: Final[int] = 42
"""Default seed used for reproducible isolation-forest fitting."""

_MAX_RANDOM_STATE: Final[int] = 2**32 - 1


def _validate_positive_int(value: object, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise AnomalyConfigurationError(
            f"{field_name} must be a positive int, got {value!r}"
        )
    return value


def _validate_max_samples(value: object) -> int | float | str:
    if isinstance(value, str):
        if value != "auto":
            raise AnomalyConfigurationError(
                "max_samples must be 'auto', a positive int, or a float "
                f"in (0, 1], got {value!r}"
            )
        return value
    if isinstance(value, bool):
        raise AnomalyConfigurationError(
            "max_samples must be 'auto', a positive int, or a float "
            f"in (0, 1], got {value!r}"
        )
    if isinstance(value, int):
        if value <= 0:
            raise AnomalyConfigurationError(
                "max_samples must be a positive int, got "
                f"{value!r}"
            )
        return value
    if isinstance(value, float):
        if not math.isfinite(value) or not 0.0 < value <= 1.0:
            raise AnomalyConfigurationError(
                "max_samples must be a finite float in (0, 1], got "
                f"{value!r}"
            )
        return value
    raise AnomalyConfigurationError(
        "max_samples must be 'auto', a positive int, or a float in "
        f"(0, 1], got {value!r}"
    )


def _validate_contamination(value: object) -> float | str:
    if isinstance(value, str):
        if value != "auto":
            raise AnomalyConfigurationError(
                "contamination must be 'auto' or a finite number in "
                f"(0, 0.5], got {value!r}"
            )
        return value
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise AnomalyConfigurationError(
            "contamination must be 'auto' or a finite number in "
            f"(0, 0.5], got {value!r}"
        )
    numeric = float(value)
    if not math.isfinite(numeric) or not 0.0 < numeric <= 0.5:
        raise AnomalyConfigurationError(
            "contamination must be 'auto' or a finite number in "
            f"(0, 0.5], got {value!r}"
        )
    return numeric


def _validate_random_state(value: object) -> int | None:
    if value is None:
        return None
    if (
        isinstance(value, bool)
        or not isinstance(value, int)
        or value < 0
        or value > _MAX_RANDOM_STATE
    ):
        raise AnomalyConfigurationError(
            "random_state must be None or an int between 0 and "
            f"{_MAX_RANDOM_STATE}, got {value!r}"
        )
    return value


@dataclass(frozen=True, slots=True)
class AnomalyModelConfig:
    """Immutable validated parameters for the isolation-forest detector.

    Attributes:
        n_estimators: Positive number of isolation trees. Defaults to
            ``100``.
        max_samples: ``"auto"`` (the default), a positive int, or a finite
            float in ``(0, 1]`` limiting the sample size used by each tree.
        contamination: ``"auto"`` or a finite number in ``(0, 0.5]`` giving
            the nominal upper-tail fraction of the cross-fitted calibration
            distribution used for one joint threshold. Defaults
            conservatively to ``0.05``. With ``"auto"``, the threshold is the
            maximum out-of-fold combined calibration score. This nominal
            target is not a guaranteed real-world false-positive rate.
        random_state: Optional seed between ``0`` and ``2**32 - 1`` (or
            ``None``). Defaults to ``42`` for reproducible results.
    """

    n_estimators: int = 100
    max_samples: int | float | str = "auto"
    contamination: float | str = 0.05
    random_state: int | None = DEFAULT_ANOMALY_RANDOM_STATE

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "n_estimators",
            _validate_positive_int(self.n_estimators, "n_estimators"),
        )
        object.__setattr__(
            self, "max_samples", _validate_max_samples(self.max_samples)
        )
        object.__setattr__(
            self,
            "contamination",
            _validate_contamination(self.contamination),
        )
        object.__setattr__(
            self,
            "random_state",
            _validate_random_state(self.random_state),
        )
