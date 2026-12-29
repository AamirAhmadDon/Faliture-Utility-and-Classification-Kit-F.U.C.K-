"""Internal fitted-state container for the anomaly detector."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

__all__ = ["FittedState"]


@dataclass(frozen=True, slots=True)
class FittedState:
    """Fitted components shared by prediction, evaluation, and persistence."""

    vectorizer: Any
    model: Any
    centroid: Any
    vocabulary: frozenset[str]
    isolation_threshold: float
    novelty_threshold: float
    reference_size: int
