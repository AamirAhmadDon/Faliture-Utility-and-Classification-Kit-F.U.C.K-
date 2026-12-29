"""Tests for ML training-data validation and preparation."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import FrozenInstanceError

import pytest

from fuckkit import (
    ConflictingTrainingLabelsError,
    EmptyTrainingDataError,
    FailureCategory,
    InsufficientTrainingDataError,
    InvalidLabelError,
    InvalidTrainingExampleError,
    TrainingDataset,
    TrainingExample,
    prepare_training_data,
)
from fuckkit.ml.data import (
    MIN_DISTINCT_LABELS,
    MIN_EXAMPLES_PER_CLASS,
    SUPPORTED_LABELS,
)


def _valid_examples() -> list[TrainingExample]:
    return [
        TrainingExample.from_description(
            "connection refused", "network_connectivity"
        ),
        TrainingExample.from_description(
            "socket reset", "network_connectivity"
        ),
        TrainingExample.from_description("request timeout", "timeout"),
        TrainingExample.from_description("deadline exceeded", "timeout"),
    ]


def test_supported_labels_match_existing_taxonomy() -> None:
    assert SUPPORTED_LABELS == tuple(
        category.value for category in FailureCategory
    )
    assert len(SUPPORTED_LABELS) == 8
    assert len(set(SUPPORTED_LABELS)) == len(SUPPORTED_LABELS)
    assert MIN_DISTINCT_LABELS == 2
    assert MIN_EXAMPLES_PER_CLASS == 2


def test_training_example_from_description_validates_and_normalizes() -> None:
    example = TrainingExample.from_description(
        "  SQLSTATE[08006] connection failed  \n",
        FailureCategory.DATABASE_CONNECTIVITY,
    )

    assert example.description == "SQLSTATE[08006] connection failed"
    assert example.label == "database_connectivity"
    assert type(example.label) is str

    trimmed_label = TrainingExample.from_description(
        "request timeout", " timeout "
    )
    assert trimmed_label.label == "timeout"


@pytest.mark.parametrize(
    "description",
    ["", "   \n\t", "!!! --- ???", "a" * 10_001, None, 123, b"bytes"],
)
def test_training_example_rejects_invalid_description(
    description: object,
) -> None:
    with pytest.raises(InvalidTrainingExampleError):
        TrainingExample.from_description(
            description,  # type: ignore[arg-type]
            "timeout",
        )


@pytest.mark.parametrize(
    "label",
    ["", "   ", "not_a_category", "TIMEOUT", None, 42, b"timeout", object()],
)
def test_training_example_rejects_invalid_label(label: object) -> None:
    with pytest.raises(InvalidLabelError):
        TrainingExample.from_description(
            "request timeout",
            label,  # type: ignore[arg-type]
        )


def test_direct_construction_stores_raw_fields_until_prepared() -> None:
    raw = TrainingExample("  request timeout  ", " timeout ")

    assert raw.description == "  request timeout  "
    assert raw.label == " timeout "

    dataset = prepare_training_data(
        [
            raw,
            TrainingExample("socket reset", "network_connectivity"),
            TrainingExample("gateway timeout", "timeout"),
            TrainingExample("connection refused", "network_connectivity"),
        ]
    )
    assert dataset.examples[0].description == "request timeout"
    assert dataset.examples[0].label == "timeout"


def test_prepare_training_data_returns_structured_dataset() -> None:
    dataset = prepare_training_data(_valid_examples())

    assert isinstance(dataset, TrainingDataset)
    assert dataset.size == 4
    assert len(dataset) == 4
    assert dataset.duplicates_removed == 0
    assert dataset.labels == ("network_connectivity", "timeout")
    assert dataset.class_counts == {
        "network_connectivity": 2,
        "timeout": 2,
    }
    assert all(
        isinstance(example, TrainingExample)
        for example in dataset.examples
    )
    counts = dataset.class_counts
    counts["timeout"] = 99
    assert dataset.class_counts["timeout"] == 2


def test_prepare_accepts_generator_iterator() -> None:
    def generate() -> Iterator[TrainingExample]:
        yield from _valid_examples()

    dataset = prepare_training_data(generate())
    assert dataset.size == 4


@pytest.mark.parametrize(
    "bad_input",
    [
        TrainingExample("request timeout", "timeout"),
        "request timeout",
        b"bytes",
        123,
        None,
    ],
)
def test_prepare_rejects_single_or_non_iterable_input(
    bad_input: object,
) -> None:
    with pytest.raises(TypeError):
        prepare_training_data(bad_input)  # type: ignore[arg-type]


def test_prepare_rejects_non_example_records() -> None:
    with pytest.raises(InvalidTrainingExampleError) as exc_info:
        prepare_training_data(
            [
                TrainingExample(
                    "connection refused", "network_connectivity"
                ),
                ("request timeout", "timeout"),  # type: ignore[list-item]
            ]
        )
    assert "training example 1" in str(exc_info.value)


@pytest.mark.parametrize("empty", [[], (), iter(())])
def test_prepare_rejects_empty_dataset(empty: object) -> None:
    with pytest.raises(EmptyTrainingDataError):
        prepare_training_data(empty)  # type: ignore[arg-type]


def test_prepare_rejects_invalid_description_with_record_context() -> None:
    examples = _valid_examples()
    examples[1] = TrainingExample(" !!! ", "network_connectivity")

    with pytest.raises(InvalidTrainingExampleError) as exc_info:
        prepare_training_data(examples)
    assert "training example 1" in str(exc_info.value)


@pytest.mark.parametrize(
    "bad_label",
    [None, "", "  ", "unknown", 42, b"timeout"],
)
def test_prepare_rejects_missing_or_invalid_label(
    bad_label: object,
) -> None:
    examples = _valid_examples()
    examples[2] = TrainingExample(
        "request timeout",
        bad_label,  # type: ignore[arg-type]
    )

    with pytest.raises(InvalidLabelError) as exc_info:
        prepare_training_data(examples)
    assert "training example 2" in str(exc_info.value)


def test_prepare_deduplicates_exact_canonical_records() -> None:
    examples = _valid_examples()
    examples.extend(
        [
            TrainingExample("  connection refused  ", "network_connectivity"),
            TrainingExample("request timeout", " timeout "),
            TrainingExample("deadline exceeded", "timeout"),
        ]
    )

    dataset = prepare_training_data(examples)

    assert dataset.size == 4
    assert dataset.duplicates_removed == 3
    assert dataset.class_counts == {
        "network_connectivity": 2,
        "timeout": 2,
    }


def test_prepare_rejects_conflicting_labels_for_same_description() -> None:
    examples = _valid_examples()
    examples.append(
        TrainingExample("connection refused", "database_connectivity")
    )

    with pytest.raises(ConflictingTrainingLabelsError) as exc_info:
        prepare_training_data(examples)
    message = str(exc_info.value)
    assert "connection refused" in message
    assert "network_connectivity" in message
    assert "database_connectivity" in message


def test_prepare_requires_at_least_two_distinct_labels() -> None:
    examples = [
        TrainingExample("request timeout", "timeout"),
        TrainingExample("deadline exceeded", "timeout"),
    ]

    with pytest.raises(InsufficientTrainingDataError) as exc_info:
        prepare_training_data(examples)
    assert "distinct failure labels" in str(exc_info.value)


def test_prepare_requires_minimum_representation_per_class() -> None:
    examples = [
        TrainingExample("request timeout", "timeout"),
        TrainingExample("request timeout", "timeout"),
        TrainingExample("connection refused", "network_connectivity"),
        TrainingExample("socket reset", "network_connectivity"),
    ]

    with pytest.raises(InsufficientTrainingDataError) as exc_info:
        prepare_training_data(examples)
    message = str(exc_info.value)
    assert "timeout" in message
    assert "2 non-duplicate" in message


def test_prepare_reports_all_underrepresented_labels() -> None:
    examples = [
        TrainingExample("request timeout", "timeout"),
        TrainingExample("connection refused", "network_connectivity"),
        TrainingExample("database failed", "database_connectivity"),
        TrainingExample("database refused", "database_connectivity"),
    ]

    with pytest.raises(InsufficientTrainingDataError) as exc_info:
        prepare_training_data(examples)
    message = str(exc_info.value)
    assert "network_connectivity" in message
    assert "timeout" in message


def test_dataset_is_immutable() -> None:
    dataset = prepare_training_data(_valid_examples())

    with pytest.raises(FrozenInstanceError):
        dataset.duplicates_removed = 1  # type: ignore[misc]


def test_training_dataset_direct_validation() -> None:
    with pytest.raises(EmptyTrainingDataError):
        TrainingDataset(examples=())
    with pytest.raises(TypeError):
        TrainingDataset(
            examples=[  # type: ignore[arg-type]
                TrainingExample("request timeout", "timeout")
            ]
        )
    with pytest.raises(TypeError):
        TrainingDataset(
            examples=tuple(_valid_examples()),
            duplicates_removed=True,
        )
