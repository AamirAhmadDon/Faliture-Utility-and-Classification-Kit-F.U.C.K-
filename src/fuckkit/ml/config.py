"""Validated configuration for the supervised ML classifier."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Final

from .errors import ModelConfigurationError

__all__ = ["DEFAULT_RANDOM_STATE", "MLModelConfig"]

DEFAULT_RANDOM_STATE: Final[int] = 42
"""Default seed used for stratified splits and model initialization."""

_MAX_RANDOM_STATE: Final[int] = 2**32 - 1


def _validate_positive_number(value: object, field_name: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value <= 0
    ):
        raise ModelConfigurationError(
            f"{field_name} must be a positive finite number, got {value!r}"
        )
    return float(value)


def _validate_positive_int(value: object, field_name: str) -> int:
    if (
        isinstance(value, bool)
        or not isinstance(value, int)
        or value <= 0
    ):
        raise ModelConfigurationError(
            f"{field_name} must be a positive int, got {value!r}"
        )
    return value


def validate_random_state(value: object) -> int | None:
    """Validate a random seed accepted by split and training operations."""
    if value is None:
        return None
    if (
        isinstance(value, bool)
        or not isinstance(value, int)
        or value < 0
        or value > _MAX_RANDOM_STATE
    ):
        raise ModelConfigurationError(
            "random_state must be None or an int between 0 and "
            f"{_MAX_RANDOM_STATE}, got {value!r}"
        )
    return value


@dataclass(frozen=True, slots=True)
class MLModelConfig:
    """Immutable hyperparameter configuration for the TF-IDF + LR pipeline.

    The default pipeline combines whole-token TF-IDF features extracted from
    the existing preprocessing pipeline with an L2-regularized multinomial
    logistic regression classifier. ``class_weight="balanced"`` compensates
    for class imbalance by default.

    Attributes:
        C: Positive finite inverse regularization strength for logistic
            regression. Defaults to ``1.0``.
        max_features: Optional positive maximum TF-IDF vocabulary size. A
            value of ``None`` uses every feature observed in training.
        ngram_range: Tuple ``(min_n, max_n)`` of positive ints with
            ``min_n <= max_n`` applied to the preprocessed token sequence.
            Defaults to ``(1, 1)`` (unigrams).
        class_weight: Either ``"balanced"`` (the default) or ``None`` to use
            scikit-learn's unweighted behavior.
        max_iter: Positive maximum number of logistic-regression solver
            iterations. Defaults to ``1000``.
    """

    C: float = 1.0
    max_features: int | None = None
    ngram_range: tuple[int, int] = (1, 1)
    class_weight: str | None = "balanced"
    max_iter: int = 1000

    def __post_init__(self) -> None:
        object.__setattr__(self, "C", _validate_positive_number(self.C, "C"))

        if self.max_features is not None:
            checked_features = _validate_positive_int(
                self.max_features, "max_features"
            )
            object.__setattr__(
                self, "max_features", checked_features
            )

        if (
            not isinstance(self.ngram_range, tuple)
            or len(self.ngram_range) != 2
            or any(
                isinstance(bound, bool)
                or not isinstance(bound, int)
                or bound < 1
                for bound in self.ngram_range
            )
            or self.ngram_range[0] > self.ngram_range[1]
        ):
            raise ModelConfigurationError(
                "ngram_range must be a tuple of two positive ints with "
                f"min_n <= max_n, got {self.ngram_range!r}"
            )

        if self.class_weight not in (None, "balanced"):
            raise ModelConfigurationError(
                "class_weight must be 'balanced' or None, got "
                f"{self.class_weight!r}"
            )

        object.__setattr__(
            self,
            "max_iter",
            _validate_positive_int(self.max_iter, "max_iter"),
        )
