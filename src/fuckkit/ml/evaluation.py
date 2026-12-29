"""Reproducible held-out splitting and structured evaluation metrics."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass

from .config import validate_random_state
from .data import (
    SUPPORTED_LABELS,
    TrainingDataset,
    TrainingExample,
    prepare_training_data,
)
from .dependencies import require_ml_dependencies
from .errors import (
    InsufficientEvaluationDataError,
    ModelConfigurationError,
)

__all__ = [
    "EvaluationResult",
    "PerClassMetrics",
    "TrainingSplit",
    "split_training_data",
]

_SUPPORTED_LABEL_SET = frozenset(SUPPORTED_LABELS)


def _validate_label(value: object, field_name: str) -> str:
    if not isinstance(value, str):
        raise TypeError(
            f"{field_name} must be a str, got {type(value).__name__}"
        )
    if value not in _SUPPORTED_LABEL_SET:
        raise ValueError(f"unsupported failure label: {value!r}")
    return value


def _validate_metric(value: object, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(
            f"{field_name} must be a number, got {type(value).__name__}"
        )
    numeric = float(value)
    if not math.isfinite(numeric) or not 0.0 <= numeric <= 1.0:
        raise ValueError(
            f"{field_name} must be a finite value between 0 and 1, got "
            f"{value!r}"
        )
    return numeric


def _validate_non_negative_int(value: object, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(
            f"{field_name} must be an int, got {type(value).__name__}"
        )
    if value < 0:
        raise ValueError(f"{field_name} must be non-negative, got {value}")
    return value


@dataclass(frozen=True, slots=True)
class PerClassMetrics:
    """Precision, recall, F1, and support for one failure category.

    Attributes:
        label: Supported failure category label.
        precision: Precision for this label (``0.0`` when undefined).
        recall: Recall for this label.
        f1: F1 score for this label.
        support: Number of held-out examples with this true label.
    """

    label: str
    precision: float
    recall: float
    f1: float
    support: int

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "label", _validate_label(self.label, "label")
        )
        object.__setattr__(
            self,
            "precision",
            _validate_metric(self.precision, "precision"),
        )
        object.__setattr__(
            self, "recall", _validate_metric(self.recall, "recall")
        )
        object.__setattr__(self, "f1", _validate_metric(self.f1, "f1"))
        object.__setattr__(
            self,
            "support",
            _validate_non_negative_int(self.support, "support"),
        )


@dataclass(frozen=True, slots=True)
class EvaluationResult:
    """Structured metrics from a held-out evaluation split.

    Attributes:
        train_size: Number of examples used to fit the evaluated model.
        test_size: Number of held-out examples used for evaluation.
        random_state: Seed used for the stratified split (or ``None``).
        labels: Sorted class labels aligned with per-class metrics and the
            confusion matrix.
        accuracy: Fraction of held-out examples predicted correctly.
        macro_precision: Unweighted mean of per-class precision.
        macro_recall: Unweighted mean of per-class recall.
        macro_f1: Unweighted mean of per-class F1 scores.
        weighted_precision: Support-weighted mean precision.
        weighted_recall: Support-weighted mean recall.
        weighted_f1: Support-weighted mean F1 score.
        per_class_metrics: Per-class metrics in ``labels`` order.
        confusion_matrix: Square integer matrix where rows are true labels
            and columns are predicted labels, both in ``labels`` order.
    """

    train_size: int
    test_size: int
    random_state: int | None
    labels: tuple[str, ...]
    accuracy: float
    macro_precision: float
    macro_recall: float
    macro_f1: float
    weighted_precision: float
    weighted_recall: float
    weighted_f1: float
    per_class_metrics: tuple[PerClassMetrics, ...]
    confusion_matrix: tuple[tuple[int, ...], ...]

    def __post_init__(self) -> None:
        if (
            isinstance(self.train_size, bool)
            or not isinstance(self.train_size, int)
            or self.train_size <= 0
        ):
            raise ValueError("train_size must be a positive int")
        if (
            isinstance(self.test_size, bool)
            or not isinstance(self.test_size, int)
            or self.test_size <= 0
        ):
            raise ValueError("test_size must be a positive int")
        if self.random_state is not None and (
            isinstance(self.random_state, bool)
            or not isinstance(self.random_state, int)
            or self.random_state < 0
        ):
            raise ValueError(
                "random_state must be None or a non-negative int"
            )
        if not isinstance(self.labels, tuple):
            raise TypeError("labels must be a tuple of strings")
        if not self.labels:
            raise ValueError("labels must not be empty")
        if len(set(self.labels)) != len(self.labels):
            raise ValueError("labels must not contain duplicates")
        for label in self.labels:
            _validate_label(label, "labels")

        for field_name in (
            "accuracy",
            "macro_precision",
            "macro_recall",
            "macro_f1",
            "weighted_precision",
            "weighted_recall",
            "weighted_f1",
        ):
            object.__setattr__(
                self,
                field_name,
                _validate_metric(getattr(self, field_name), field_name),
            )

        if not isinstance(self.per_class_metrics, tuple) or not all(
            isinstance(metrics, PerClassMetrics)
            for metrics in self.per_class_metrics
        ):
            raise TypeError(
                "per_class_metrics must be a tuple of PerClassMetrics"
            )
        if tuple(
            metrics.label for metrics in self.per_class_metrics
        ) != self.labels:
            raise ValueError(
                "per_class_metrics labels must match labels in order"
            )

        if not isinstance(self.confusion_matrix, tuple) or len(
            self.confusion_matrix
        ) != len(self.labels):
            raise ValueError(
                "confusion_matrix must be a square tuple matching labels"
            )
        for row in self.confusion_matrix:
            if not isinstance(row, tuple) or len(row) != len(self.labels):
                raise ValueError(
                    "confusion_matrix rows must match the number of labels"
                )
            for value in row:
                _validate_non_negative_int(value, "confusion_matrix entry")


@dataclass(frozen=True, slots=True)
class TrainingSplit:
    """Deterministic stratified train/test split of validated examples.

    Attributes:
        train_examples: Training examples in original relative order.
        test_examples: Held-out examples in original relative order.
        random_state: Seed used for the split (or ``None``).
    """

    train_examples: tuple[TrainingExample, ...]
    test_examples: tuple[TrainingExample, ...]
    random_state: int | None

    def __post_init__(self) -> None:
        for field_name in ("train_examples", "test_examples"):
            examples = getattr(self, field_name)
            if not isinstance(examples, tuple) or not all(
                isinstance(example, TrainingExample)
                for example in examples
            ):
                raise TypeError(
                    f"{field_name} must be a tuple of TrainingExample"
                )
            if not examples:
                raise ValueError(f"{field_name} must not be empty")
        validate_random_state(self.random_state)

    @property
    def train_size(self) -> int:
        """Number of training examples."""
        return len(self.train_examples)

    @property
    def test_size(self) -> int:
        """Number of held-out test examples."""
        return len(self.test_examples)


def split_training_data(
    training_data: Iterable[TrainingExample] | TrainingDataset,
    *,
    test_size: float = 0.25,
    random_state: int | None = 42,
) -> TrainingSplit:
    """Create a reproducible stratified train/test split.

    The dataset is validated first. Every class must be represented in both
    the training and test portions; otherwise
    :class:`InsufficientEvaluationDataError` is raised rather than producing
    misleading metrics. Examples are split with scikit-learn's stratified
    shuffle using the supplied seed and then returned in their original
    relative order.

    Args:
        training_data: Validated dataset or iterable of
            :class:`TrainingExample` records.
        test_size: Fraction of examples reserved for testing; must be
            strictly between 0 and 1. Defaults to ``0.25``.
        random_state: Seed for the split. Defaults to ``42`` and may be
            ``None`` for a non-deterministic split.

    Returns:
        A :class:`TrainingSplit` with both classes represented on each side.

    Raises:
        TypeError: If ``training_data`` is not an iterable of examples.
        TrainingDataError: If the examples fail training-data validation.
        ModelConfigurationError: If ``test_size`` or ``random_state`` is
            invalid.
        InsufficientEvaluationDataError: If a stratified split cannot place
            at least one example of every label in both portions.
        MLDependencyError: If scikit-learn is not installed.
    """
    if isinstance(training_data, TrainingDataset):
        dataset = prepare_training_data(training_data.examples)
    else:
        dataset = prepare_training_data(training_data)

    if (
        isinstance(test_size, bool)
        or not isinstance(test_size, (int, float))
        or not math.isfinite(float(test_size))
        or not 0.0 < float(test_size) < 1.0
    ):
        raise ModelConfigurationError(
            "test_size must be a finite number strictly between 0 and 1, "
            f"got {test_size!r}"
        )
    fraction = float(test_size)
    seed = validate_random_state(random_state)

    labels = list(dataset.labels)
    class_count = len(labels)
    total = len(dataset.examples)
    requested_test = math.ceil(total * fraction)
    if (
        requested_test < class_count
        or total - requested_test < class_count
    ):
        raise InsufficientEvaluationDataError(
            "dataset is too small for a stratified evaluation split: "
            f"{total} examples across {class_count} labels with "
            f"test_size={fraction} yields {requested_test} test and "
            f"{total - requested_test} training examples; each split needs "
            "at least one example per label. Add examples or use fit() "
            "without evaluation."
        )

    backend = require_ml_dependencies()
    y = [example.label for example in dataset.examples]
    indices = list(range(total))
    try:
        train_indices, test_indices = backend.train_test_split(
            indices,
            test_size=fraction,
            random_state=seed,
            shuffle=True,
            stratify=y,
        )
    except ValueError as exc:
        raise InsufficientEvaluationDataError(
            f"could not create a stratified train/test split: {exc}"
        ) from exc

    train_examples = tuple(
        dataset.examples[index] for index in sorted(train_indices)
    )
    test_examples = tuple(
        dataset.examples[index] for index in sorted(test_indices)
    )
    train_labels = {example.label for example in train_examples}
    test_labels = {example.label for example in test_examples}
    expected_labels = set(labels)
    if train_labels != expected_labels or test_labels != expected_labels:
        raise InsufficientEvaluationDataError(
            "stratified split did not place every label in both training "
            "and test portions; add more examples per label"
        )

    return TrainingSplit(
        train_examples=train_examples,
        test_examples=test_examples,
        random_state=seed,
    )


def _build_evaluation_result(
    y_true: list[str],
    y_pred: list[str],
    *,
    labels: tuple[str, ...],
    train_size: int,
    test_size: int,
    random_state: int | None,
) -> EvaluationResult:
    """Compute structured metrics for held-out predictions."""
    backend = require_ml_dependencies()
    accuracy = float(backend.accuracy_score(y_true, y_pred))

    precision, recall, f1, support = (
        backend.precision_recall_fscore_support(
            y_true,
            y_pred,
            labels=labels,
            zero_division=0.0,
            average=None,
        )
    )
    macro_precision, macro_recall, macro_f1, _ = (
        backend.precision_recall_fscore_support(
            y_true,
            y_pred,
            labels=labels,
            zero_division=0.0,
            average="macro",
        )
    )
    weighted_precision, weighted_recall, weighted_f1, _ = (
        backend.precision_recall_fscore_support(
            y_true,
            y_pred,
            labels=labels,
            zero_division=0.0,
            average="weighted",
        )
    )
    matrix = backend.confusion_matrix(y_true, y_pred, labels=labels)

    per_class = tuple(
        PerClassMetrics(
            label=label,
            precision=float(precision[index]),
            recall=float(recall[index]),
            f1=float(f1[index]),
            support=int(support[index]),
        )
        for index, label in enumerate(labels)
    )
    confusion = tuple(
        tuple(int(value) for value in row)
        for row in matrix
    )
    return EvaluationResult(
        train_size=train_size,
        test_size=test_size,
        random_state=random_state,
        labels=labels,
        accuracy=accuracy,
        macro_precision=float(macro_precision),
        macro_recall=float(macro_recall),
        macro_f1=float(macro_f1),
        weighted_precision=float(weighted_precision),
        weighted_recall=float(weighted_recall),
        weighted_f1=float(weighted_f1),
        per_class_metrics=per_class,
        confusion_matrix=confusion,
    )
