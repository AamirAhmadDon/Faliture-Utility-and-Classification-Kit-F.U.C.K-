"""Evaluation of anomaly decisions on independently labelled examples.

The anomaly detector itself is unsupervised and requires no labels to fit.
Metrics are produced only when callers supply a separate labelled evaluation
collection whose binary labels are independently known. Training scores and
classification-engine outputs are never used as evaluation ground truth.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Self

from ..validation import DescriptionValidationError, validate_description
from .dependencies import require_anomaly_dependencies
from .errors import (
    AnomalyEvaluationDataError,
    AnomalyModelNotTrainedError,
    EmptyAnomalyEvaluationDataError,
    InsufficientAnomalyEvaluationDataError,
    InvalidAnomalyEvaluationExampleError,
)

if TYPE_CHECKING:
    from .engine import AnomalyDetector

__all__ = [
    "AnomalyEvaluationExample",
    "AnomalyEvaluationResult",
    "evaluate_anomaly_detector",
]


def _validate_description(value: object) -> str:
    try:
        return validate_description(value)  # type: ignore[arg-type]
    except (TypeError, DescriptionValidationError) as exc:
        raise InvalidAnomalyEvaluationExampleError(
            f"invalid evaluation description: {exc}"
        ) from exc


def _validate_label(value: object) -> bool:
    if not isinstance(value, bool):
        raise InvalidAnomalyEvaluationExampleError(
            "is_anomaly must be a bool, got "
            f"{type(value).__name__}"
        )
    return value


@dataclass(frozen=True, slots=True)
class AnomalyEvaluationExample:
    """Immutable labelled example for independent anomaly evaluation.

    Direct construction stores fields as supplied; use
    :meth:`from_description` for immediate validation. Evaluation always
    re-validates every record. The label must come from an independent source
    (for example manual review); it must not be derived from the detector
    being evaluated or from a classification engine.

    Attributes:
        description: Failure description text.
        is_anomaly: Independently known ground-truth anomaly status.
    """

    description: str
    is_anomaly: bool

    @classmethod
    def from_description(
        cls,
        description: str,
        is_anomaly: bool,
    ) -> Self:
        """Create a validated labelled evaluation example.

        Args:
            description: Failure description to validate and trim.
            is_anomaly: Independent boolean ground-truth anomaly label.

        Returns:
            A validated :class:`AnomalyEvaluationExample`.

        Raises:
            InvalidAnomalyEvaluationExampleError: If the description fails
                validation or ``is_anomaly`` is not a bool.
        """
        return cls(
            description=_validate_description(description),
            is_anomaly=_validate_label(is_anomaly),
        )


def _validate_metric(value: object, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(
            f"{field_name} must be a number, got "
            f"{type(value).__name__}"
        )
    numeric = float(value)
    if not math.isfinite(numeric) or not 0.0 <= numeric <= 1.0:
        raise ValueError(
            f"{field_name} must be a finite value between 0 and 1, got "
            f"{value!r}"
        )
    return numeric


def _validate_count(value: object, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(
            f"{field_name} must be an int, got {type(value).__name__}"
        )
    if value < 0:
        raise ValueError(
            f"{field_name} must be non-negative, got {value}"
        )
    return value


@dataclass(frozen=True, slots=True)
class AnomalyEvaluationResult:
    """Structured metrics from independently labelled evaluation examples.

    Positive means anomalous (``is_anomaly=True``). Precision, recall, F1,
    ROC-AUC, and average precision are reported for the anomalous class.
    Confusion-matrix rows are true labels and columns are predicted labels,
    both ordered ``(normal, anomaly)``. Metrics depend on the detector's
    existing score threshold and on the representativeness of the supplied
    evaluation examples; they are not training scores.

    Attributes:
        example_count: Number of unique evaluation examples scored.
        normal_count: Number of true-normal evaluation examples.
        anomaly_count: Number of true-anomalous evaluation examples.
        precision: Precision for the anomalous class.
        recall: Recall for the anomalous class.
        f1: F1 score for the anomalous class.
        roc_auc: Area under the ROC curve using continuous anomaly scores.
        average_precision: Average precision using continuous anomaly scores.
        score_threshold: Detector decision threshold applied unchanged.
        confusion_matrix: ``((tn, fp), (fn, tp))`` counts.
    """

    example_count: int
    normal_count: int
    anomaly_count: int
    precision: float
    recall: float
    f1: float
    roc_auc: float
    average_precision: float
    score_threshold: float
    confusion_matrix: tuple[tuple[int, int], tuple[int, int]]

    def __post_init__(self) -> None:
        example_count = _validate_count(
            self.example_count, "example_count"
        )
        normal_count = _validate_count(self.normal_count, "normal_count")
        anomaly_count = _validate_count(
            self.anomaly_count, "anomaly_count"
        )
        if example_count <= 0:
            raise ValueError("example_count must be a positive int")
        if normal_count <= 0 or anomaly_count <= 0:
            raise ValueError(
                "normal_count and anomaly_count must both be positive"
            )
        if normal_count + anomaly_count != example_count:
            raise ValueError(
                "normal_count plus anomaly_count must equal example_count"
            )
        for field_name in (
            "precision",
            "recall",
            "f1",
            "roc_auc",
            "average_precision",
        ):
            object.__setattr__(
                self,
                field_name,
                _validate_metric(getattr(self, field_name), field_name),
            )
        threshold = self.score_threshold
        if isinstance(threshold, bool) or not isinstance(
            threshold, (int, float)
        ):
            raise TypeError(
                "score_threshold must be a number, got "
                f"{type(threshold).__name__}"
            )
        threshold_value = float(threshold)
        if not math.isfinite(threshold_value):
            raise ValueError(
                f"score_threshold must be finite, got {threshold!r}"
            )
        object.__setattr__(self, "score_threshold", threshold_value)

        matrix = self.confusion_matrix
        if not isinstance(matrix, tuple) or len(matrix) != 2:
            raise ValueError(
                "confusion_matrix must be a 2x2 tuple of integer counts"
            )
        rows: list[tuple[int, int]] = []
        for row in matrix:
            if not isinstance(row, tuple) or len(row) != 2:
                raise ValueError(
                    "confusion_matrix must be a 2x2 tuple of integer counts"
                )
            values = (
                _validate_count(row[0], "confusion_matrix entry"),
                _validate_count(row[1], "confusion_matrix entry"),
            )
            rows.append(values)
        tn, fp = rows[0]
        fn, tp = rows[1]
        if tn + fp != normal_count or fn + tp != anomaly_count:
            raise ValueError(
                "confusion_matrix row sums must match normal_count and "
                "anomaly_count"
            )
        if tn + fp + fn + tp != example_count:
            raise ValueError(
                "confusion_matrix total must equal example_count"
            )


def _prepare_examples(
    examples: object,
) -> tuple[AnomalyEvaluationExample, ...]:
    if isinstance(examples, (str, bytes, AnomalyEvaluationExample)):
        raise TypeError(
            "examples must be an iterable of AnomalyEvaluationExample "
            f"instances, not a single {type(examples).__name__}"
        )
    try:
        iterator = iter(examples)  # type: ignore[arg-type]
    except TypeError:
        raise TypeError(
            "examples must be an iterable of AnomalyEvaluationExample "
            f"instances, got {type(examples).__name__}"
        ) from None

    validated: list[AnomalyEvaluationExample] = []
    seen: dict[str, bool] = {}
    for index, example in enumerate(iterator):
        if not isinstance(example, AnomalyEvaluationExample):
            raise InvalidAnomalyEvaluationExampleError(
                f"evaluation example {index} must be an "
                f"AnomalyEvaluationExample, got "
                f"{type(example).__name__}"
            )
        try:
            description = validate_description(example.description)
        except (TypeError, DescriptionValidationError) as exc:
            raise InvalidAnomalyEvaluationExampleError(
                f"evaluation example {index}: invalid description: {exc}"
            ) from exc
        if not isinstance(example.is_anomaly, bool):
            raise InvalidAnomalyEvaluationExampleError(
                f"evaluation example {index}: is_anomaly must be a bool, "
                f"got {type(example.is_anomaly).__name__}"
            )
        previous = seen.get(description)
        if previous is not None:
            if previous is not example.is_anomaly:
                raise AnomalyEvaluationDataError(
                    f"evaluation example {index} conflicts with an earlier "
                    f"example for description {description!r}: labels "
                    f"{previous!r} and {example.is_anomaly!r}"
                )
            continue
        seen[description] = example.is_anomaly
        validated.append(
            AnomalyEvaluationExample(
                description=description,
                is_anomaly=example.is_anomaly,
            )
        )

    if not validated:
        raise EmptyAnomalyEvaluationDataError(
            "labelled evaluation data must contain at least one example"
        )
    normal_count = sum(
        1 for example in validated if not example.is_anomaly
    )
    anomaly_count = len(validated) - normal_count
    if normal_count == 0 or anomaly_count == 0:
        raise InsufficientAnomalyEvaluationDataError(
            "labelled evaluation requires at least one normal "
            "(is_anomaly=False) and one anomalous (is_anomaly=True) "
            f"example; got {normal_count} normal and {anomaly_count} "
            "anomalous"
        )
    return tuple(validated)


def evaluate_anomaly_detector(
    detector: AnomalyDetector,
    examples: Iterable[AnomalyEvaluationExample],
) -> AnomalyEvaluationResult:
    """Evaluate a trained detector on independently labelled examples.

    The detector is never refitted and its threshold is never tuned here;
    each example is scored through the detector's normal prediction path.
    Precision, recall, F1, ROC-AUC, and average precision are computed for
    the anomalous (positive) class. Both normal and anomalous examples must
    be present so score-ranking metrics are meaningful.

    Args:
        detector: Trained :class:`fuckkit.anomaly.AnomalyDetector`.
        examples: Iterable of independently labelled
            :class:`AnomalyEvaluationExample` values.

    Returns:
        An immutable :class:`AnomalyEvaluationResult`.

    Raises:
        TypeError: If ``detector`` has the wrong type or ``examples`` is not
            a valid iterable of examples.
        AnomalyModelNotTrainedError: If ``detector`` is untrained.
        InvalidAnomalyEvaluationExampleError: If an example is malformed.
        EmptyAnomalyEvaluationDataError: If no examples are supplied.
        AnomalyEvaluationDataError: If duplicate descriptions conflict.
        InsufficientAnomalyEvaluationDataError: If either class is absent.
        AnomalyDependencyError: If scikit-learn is unavailable.
    """
    from .engine import AnomalyDetector

    if not isinstance(detector, AnomalyDetector):
        raise TypeError(
            "detector must be an AnomalyDetector, got "
            f"{type(detector).__name__}"
        )
    if not detector.is_trained:
        raise AnomalyModelNotTrainedError(
            "anomaly detector is not trained; call fit() or load() "
            "before evaluate()"
        )
    validated = _prepare_examples(examples)

    y_true: list[int] = []
    y_pred: list[int] = []
    scores: list[float] = []
    for example in validated:
        result = detector.predict(example.description)
        y_true.append(1 if example.is_anomaly else 0)
        y_pred.append(1 if result.is_anomaly else 0)
        scores.append(result.anomaly_score)

    backend = require_anomaly_dependencies()
    precision, recall, f1, _ = (
        backend.precision_recall_fscore_support(
            y_true,
            y_pred,
            average="binary",
            pos_label=1,
            zero_division=0.0,
        )
    )
    roc_auc = float(backend.roc_auc_score(y_true, scores))
    average_precision = float(
        backend.average_precision_score(y_true, scores)
    )
    matrix = backend.confusion_matrix(
        y_true, y_pred, labels=[0, 1]
    )
    confusion = (
        (int(matrix[0][0]), int(matrix[0][1])),
        (int(matrix[1][0]), int(matrix[1][1])),
    )
    normal_count = sum(
        1 for example in validated if not example.is_anomaly
    )
    anomaly_count = len(validated) - normal_count
    threshold = detector.score_threshold
    if threshold is None:
        raise AnomalyModelNotTrainedError(
            "anomaly detector is not trained; call fit() or load() "
            "before evaluate()"
        )
    return AnomalyEvaluationResult(
        example_count=len(validated),
        normal_count=normal_count,
        anomaly_count=anomaly_count,
        precision=float(precision),
        recall=float(recall),
        f1=float(f1),
        roc_auc=roc_auc,
        average_precision=average_precision,
        score_threshold=threshold,
        confusion_matrix=confusion,
    )
