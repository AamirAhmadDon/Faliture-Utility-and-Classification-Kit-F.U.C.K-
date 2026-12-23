"""Tests for FUCK™ data models."""

from __future__ import annotations

from dataclasses import FrozenInstanceError, fields

import pytest

import fuckkit
from fuckkit import FailureRecord, validate_description
from fuckkit.models import FailureRecord as ModelsFailureRecord
from fuckkit.validation import (
    MAX_DESCRIPTION_LENGTH,
    DescriptionTooLongError,
    EmptyDescriptionError,
    NonAlphanumericDescriptionError,
)


def test_package_exposes_public_api() -> None:
    assert fuckkit.__version__ == "0.1.0"
    assert FailureRecord is ModelsFailureRecord
    assert fuckkit.validate_description is validate_description


def test_from_description_keeps_raw_and_trims_validated() -> None:
    raw = "  Disk /dev/sda reported an I/O error.\n"
    record = FailureRecord.from_description(raw)

    assert record.original_description == raw
    assert record.validated_description == (
        "Disk /dev/sda reported an I/O error."
    )


def test_from_description_clean_input_keeps_original_and_validated() -> None:
    text = "Replica db-02 is unreachable (timeout=30s)."
    record = FailureRecord.from_description(text)

    assert record.original_description == text
    assert record.validated_description == text


def test_from_description_preserves_multiline_and_unicode_content() -> None:
    raw = "  Überhitzung erkannt.\nPumpe: P-17\n\tTemperatur: 92 °C\n"
    record = FailureRecord.from_description(raw)

    assert record.original_description == raw
    assert record.validated_description == (
        "Überhitzung erkannt.\nPumpe: P-17\n\tTemperatur: 92 °C"
    )


def test_direct_construction_stores_both_descriptions() -> None:
    record = FailureRecord(
        original_description="Pump offline",
        validated_description="Pump offline",
    )

    assert record.original_description == "Pump offline"
    assert record.validated_description == "Pump offline"


def test_failure_record_is_immutable() -> None:
    record = FailureRecord.from_description("Disk failure")

    with pytest.raises(FrozenInstanceError):
        record.validated_description = "changed"  # type: ignore[misc]

    assert record.validated_description == "Disk failure"


def test_failure_record_fields_match_current_scope() -> None:
    assert [field.name for field in fields(FailureRecord)] == [
        "original_description",
        "validated_description",
    ]


@pytest.mark.parametrize(
    ("raw", "exception_type"),
    [
        pytest.param("", EmptyDescriptionError, id="empty"),
        pytest.param(
            "   \n\t", EmptyDescriptionError, id="whitespace-only"
        ),
        pytest.param(
            "!!! --- ???",
            NonAlphanumericDescriptionError,
            id="punctuation-only",
        ),
        pytest.param(
            "a" * (MAX_DESCRIPTION_LENGTH + 1),
            DescriptionTooLongError,
            id="too-long",
        ),
    ],
)
def test_from_description_propagates_validation_errors(
    raw: str, exception_type: type[Exception]
) -> None:
    with pytest.raises(exception_type):
        FailureRecord.from_description(raw)


def test_from_description_rejects_non_string_input() -> None:
    with pytest.raises(TypeError, match="description must be a str, got int"):
        FailureRecord.from_description(123)  # type: ignore[arg-type]
