"""Validation and preparation of labelled training data.

The ML engine uses the existing :class:`fuckkit.default_rules.FailureCategory`
vocabulary. Training records are immutable :class:`TrainingExample` values;
direct construction stores fields as supplied, while
:meth:`TrainingExample.from_description` and
:func:`prepare_training_data` validate descriptions and labels explicitly.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass

from ..default_rules import FailureCategory
from ..validation import DescriptionValidationError, validate_description
from .errors import (
    ConflictingTrainingLabelsError,
    EmptyTrainingDataError,
    InsufficientTrainingDataError,
    InvalidLabelError,
    InvalidTrainingExampleError,
)

__all__ = [
    "MIN_DISTINCT_LABELS",
    "MIN_EXAMPLES_PER_CLASS",
    "SUPPORTED_LABELS",
    "TrainingDataset",
    "TrainingExample",
    "prepare_training_data",
]

MIN_DISTINCT_LABELS = 2
"""Minimum number of distinct failure categories needed for training."""

MIN_EXAMPLES_PER_CLASS = 2
"""Minimum number of non-duplicate examples required for each category."""

SUPPORTED_LABELS: tuple[str, ...] = tuple(
    category.value for category in FailureCategory
)
"""Supported taxonomy labels in :class:`FailureCategory` declaration order."""

_SUPPORTED_LABEL_SET = frozenset(SUPPORTED_LABELS)


def _validate_description(value: object, *, index: int | None) -> str:
    """Validate a training description and attach record context on failure."""
    prefix = "" if index is None else f"training example {index}: "
    try:
        return validate_description(value)  # type: ignore[arg-type]
    except (TypeError, DescriptionValidationError) as exc:
        raise InvalidTrainingExampleError(
            f"{prefix}invalid description: {exc}"
        ) from exc


def _validate_label(value: object, *, index: int | None) -> str:
    """Validate a label against the built-in failure taxonomy."""
    prefix = "" if index is None else f"training example {index}: "
    if isinstance(value, FailureCategory):
        label = value.value
    elif isinstance(value, str):
        label = value.strip()
    else:
        raise InvalidLabelError(
            f"{prefix}label must be a str or FailureCategory, got "
            f"{type(value).__name__}"
        )
    if not label:
        raise InvalidLabelError(f"{prefix}label must not be empty")
    if label not in _SUPPORTED_LABEL_SET:
        supported = ", ".join(SUPPORTED_LABELS)
        raise InvalidLabelError(
            f"{prefix}unsupported failure label {label!r}; supported labels: "
            f"{supported}"
        )
    return label


@dataclass(frozen=True, slots=True)
class TrainingExample:
    """Immutable labelled failure description.

    Direct construction stores ``description`` and ``label`` as supplied.
    Use :meth:`from_description` for immediate validation, and note that
    :func:`prepare_training_data` always validates every field again.

    Attributes:
        description: Failure description text.
        label: Failure category label from :class:`FailureCategory`.
    """

    description: str
    label: str

    @classmethod
    def from_description(
        cls,
        description: str,
        label: str | FailureCategory,
    ) -> TrainingExample:
        """Create a validated training example.

        Args:
            description: Failure description to validate and trim.
            label: A :class:`FailureCategory` or one of its string values.

        Returns:
            A validated :class:`TrainingExample` with surrounding whitespace
            removed from the description and the canonical string label.

        Raises:
            InvalidTrainingExampleError: If ``description`` is not a valid
                failure description.
            InvalidLabelError: If ``label`` is missing, not a string or
                ``FailureCategory``, or not in the built-in taxonomy.
        """
        return cls(
            description=_validate_description(description, index=None),
            label=_validate_label(label, index=None),
        )


@dataclass(frozen=True, slots=True)
class TrainingDataset:
    """Validated, de-duplicated training examples produced by preparation.

    Instances are normally created with :func:`prepare_training_data`, which
    enforces class representation and duplicate handling. ``examples`` is an
    immutable tuple in original first-occurrence order.

    Attributes:
        examples: Validated, de-duplicated training examples.
        duplicates_removed: Number of exact duplicate records dropped during
            preparation.
    """

    examples: tuple[TrainingExample, ...]
    duplicates_removed: int = 0

    def __post_init__(self) -> None:
        if not isinstance(self.examples, tuple) or not all(
            isinstance(example, TrainingExample)
            for example in self.examples
        ):
            raise TypeError(
                "examples must be a tuple of TrainingExample instances"
            )
        if not self.examples:
            raise EmptyTrainingDataError(
                "training data must contain at least one example"
            )
        if (
            not isinstance(self.duplicates_removed, int)
            or isinstance(self.duplicates_removed, bool)
            or self.duplicates_removed < 0
        ):
            raise TypeError(
                "duplicates_removed must be a non-negative int"
            )

    @property
    def size(self) -> int:
        """Number of de-duplicated training examples."""
        return len(self.examples)

    @property
    def labels(self) -> tuple[str, ...]:
        """Sorted tuple of distinct labels present in the dataset."""
        return tuple(sorted({example.label for example in self.examples}))

    @property
    def class_counts(self) -> dict[str, int]:
        """Return a fresh mapping of each label to its example count."""
        counts = Counter(example.label for example in self.examples)
        return {label: counts[label] for label in sorted(counts)}

    def __len__(self) -> int:
        return len(self.examples)


def prepare_training_data(
    examples: Iterable[TrainingExample],
) -> TrainingDataset:
    """Validate, de-duplicate, and check a labelled training collection.

    Validation is deterministic and order-preserving:

    * The input must be an iterable of :class:`TrainingExample` values (not a
      single example, string, or mapping).
    * Every description is re-validated with the existing description
      validator and trimmed; every label must be a supported
      :class:`FailureCategory` value.
    * Exact duplicate canonical records (same validated description and same
      label) are dropped, keeping the first occurrence. If the same validated
      description appears with different labels, a
      :class:`ConflictingTrainingLabelsError` is raised rather than silently
      choosing one.
    * After de-duplication, at least two distinct labels must remain and each
      label must have at least :data:`MIN_EXAMPLES_PER_CLASS` examples.

    Args:
        examples: Iterable of labelled :class:`TrainingExample` records.

    Returns:
        A :class:`TrainingDataset` containing validated unique examples.

    Raises:
        TypeError: If ``examples`` is a string, a single example, or not
            iterable.
        EmptyTrainingDataError: If no examples are supplied.
        InvalidTrainingExampleError: If any record is not a
            :class:`TrainingExample` or has an invalid description.
        InvalidLabelError: If a label is missing, malformed, or unsupported.
        ConflictingTrainingLabelsError: If one description has two labels.
        InsufficientTrainingDataError: If fewer than two labels remain or any
            label has fewer than two unique examples.
    """
    if isinstance(examples, TrainingDataset):
        return prepare_training_data(examples.examples)
    if isinstance(examples, (str, bytes, TrainingExample)):
        raise TypeError(
            "examples must be an iterable of TrainingExample instances, "
            f"not a single {type(examples).__name__}"
        )
    try:
        iterator = iter(examples)
    except TypeError:
        raise TypeError(
            "examples must be an iterable of TrainingExample instances, "
            f"got {type(examples).__name__}"
        ) from None

    validated: list[TrainingExample] = []
    first_seen: dict[str, tuple[int, str]] = {}
    duplicates_removed = 0

    for index, example in enumerate(iterator):
        if not isinstance(example, TrainingExample):
            raise InvalidTrainingExampleError(
                f"training example {index} must be a TrainingExample, got "
                f"{type(example).__name__}"
            )
        description = _validate_description(example.description, index=index)
        label = _validate_label(example.label, index=index)

        previous = first_seen.get(description)
        if previous is not None:
            first_index, previous_label = previous
            if previous_label != label:
                raise ConflictingTrainingLabelsError(
                    f"training example {index} conflicts with example "
                    f"{first_index} for the same description "
                    f"{description!r}: labels {previous_label!r} and "
                    f"{label!r}"
                )
            duplicates_removed += 1
            continue

        first_seen[description] = (index, label)
        validated.append(
            TrainingExample(description=description, label=label)
        )

    if not validated:
        raise EmptyTrainingDataError(
            "training data must contain at least one example"
        )

    counts = Counter(example.label for example in validated)
    if len(counts) < MIN_DISTINCT_LABELS:
        raise InsufficientTrainingDataError(
            f"at least {MIN_DISTINCT_LABELS} distinct failure labels are "
            f"required; got {len(counts)}"
        )
    underrepresented = {
        label: count
        for label, count in sorted(counts.items())
        if count < MIN_EXAMPLES_PER_CLASS
    }
    if underrepresented:
        details = ", ".join(
            f"{label!r} ({count})"
            for label, count in underrepresented.items()
        )
        raise InsufficientTrainingDataError(
            f"each failure label requires at least "
            f"{MIN_EXAMPLES_PER_CLASS} non-duplicate training examples; "
            f"underrepresented labels: {details}"
        )

    return TrainingDataset(
        examples=tuple(validated),
        duplicates_removed=duplicates_removed,
    )
