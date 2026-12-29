"""Structured prediction results for the supervised ML engine."""

from __future__ import annotations

import math
from dataclasses import dataclass

from .data import SUPPORTED_LABELS

__all__ = ["ClassProbability", "PredictionResult"]

_SUPPORTED_LABEL_SET = frozenset(SUPPORTED_LABELS)


def _validate_probability(value: object) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value < 0.0
        or value > 1.0
    ):
        raise ValueError(
            "probability must be a finite number between 0 and 1, got "
            f"{value!r}"
        )
    return float(value)


@dataclass(frozen=True, slots=True)
class ClassProbability:
    """Model-estimated probability for one supported failure category.

    Attributes:
        label: Supported failure category label.
        probability: Model probability for the label, between 0 and 1.
    """

    label: str
    probability: float

    def __post_init__(self) -> None:
        if not isinstance(self.label, str):
            raise TypeError(
                f"label must be a str, got {type(self.label).__name__}"
            )
        if self.label not in _SUPPORTED_LABEL_SET:
            raise ValueError(
                f"unsupported failure label: {self.label!r}"
            )
        if isinstance(self.probability, bool) or not isinstance(
            self.probability, (int, float)
        ):
            raise TypeError(
                "probability must be a number, got "
                f"{type(self.probability).__name__}"
            )
        object.__setattr__(
            self, "probability", _validate_probability(self.probability)
        )


@dataclass(frozen=True, slots=True)
class PredictionResult:
    """Immutable result of an ML category prediction.

    ``confidence`` is the model-estimated probability assigned to the
    predicted category. It reflects model output under the training data and
    hyperparameters only; it is not a calibrated guarantee or a measure of
    real-world reliability, and it is not a root-cause diagnosis.

    Attributes:
        original_description: Original description supplied by the caller.
        category: Predicted failure category label.
        probabilities: Tuple of class probabilities returned by the model.
            Results produced by :class:`fuckkit.ml.MLClassifier` include every
            class supported by the trained model, ordered by descending
            probability and then ascending label.
    """

    original_description: str
    category: str
    probabilities: tuple[ClassProbability, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.original_description, str):
            raise TypeError(
                "original_description must be a str, got "
                f"{type(self.original_description).__name__}"
            )
        if not isinstance(self.category, str):
            raise TypeError(
                f"category must be a str, got {type(self.category).__name__}"
            )
        if self.category not in _SUPPORTED_LABEL_SET:
            raise ValueError(
                f"unsupported failure label: {self.category!r}"
            )
        if not isinstance(self.probabilities, tuple) or not all(
            isinstance(entry, ClassProbability)
            for entry in self.probabilities
        ):
            raise TypeError(
                "probabilities must be a tuple of ClassProbability instances"
            )
        if not self.probabilities:
            raise ValueError("probabilities must not be empty")

        labels = [entry.label for entry in self.probabilities]
        if len(set(labels)) != len(labels):
            raise ValueError(
                "probabilities must not contain duplicate labels"
            )
        if self.category not in labels:
            raise ValueError(
                "category must be present in probabilities"
            )

    def probability_for(self, label: str) -> float:
        """Return the model probability for a supported class label.

        Args:
            label: Supported failure category label.

        Returns:
            The probability assigned to ``label``.

        Raises:
            KeyError: If ``label`` is not among the predicted probabilities.
        """
        for entry in self.probabilities:
            if entry.label == label:
                return entry.probability
        raise KeyError(label)

    @property
    def confidence(self) -> float:
        """Model probability assigned to the predicted category."""
        return self.probability_for(self.category)

    def as_dict(self) -> dict[str, float]:
        """Return a fresh mapping of labels to probabilities."""
        return {
            entry.label: entry.probability
            for entry in self.probabilities
        }
