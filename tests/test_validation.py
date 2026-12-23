"""Tests for FUCK™ input validation."""

from __future__ import annotations

import pytest

from fuckkit.validation import (
    MAX_DESCRIPTION_LENGTH,
    DescriptionTooLongError,
    DescriptionValidationError,
    EmptyDescriptionError,
    NonAlphanumericDescriptionError,
    validate_description,
)


# ---------------------------------------------------------------------------
# Valid input
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("description", "expected"),
    [
        pytest.param("Disk failure", "Disk failure", id="simple"),
        pytest.param(
            "Disk /dev/sda reported an I/O error (code 5).",
            "Disk /dev/sda reported an I/O error (code 5).",
            id="technical-with-punctuation",
        ),
        pytest.param("A", "A", id="single-letter"),
        pytest.param("7", "7", id="single-digit"),
        pytest.param("ERR-503", "ERR-503", id="code"),
        pytest.param(" pump stopped ", "pump stopped", id="needs-trimming"),
    ],
)
def test_validate_description_accepts_valid_text(
    description: str, expected: str
) -> None:
    assert validate_description(description) == expected


def test_validate_description_preserves_mixed_case() -> None:
    text = "Disk Failure in RAID Controller: iOS App Crashed After UPDATE"
    assert validate_description(text) == text


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        pytest.param("  disk full  ", "disk full", id="spaces"),
        pytest.param(
            "\tnetwork timeout\n",
            "network timeout",
            id="tab-and-newline",
        ),
        pytest.param(
            " \r\n\t Database connection refused \t\r\n ",
            "Database connection refused",
            id="mixed-whitespace",
        ),
        pytest.param(
            "\n\nPump overheated",
            "Pump overheated",
            id="leading-newlines",
        ),
        pytest.param(
            "Sensor reading invalid   ",
            "Sensor reading invalid",
            id="trailing-spaces",
        ),
        pytest.param(
            "\u00a0Replica lag detected\u3000",
            "Replica lag detected",
            id="unicode-whitespace",
        ),
    ],
)
def test_validate_description_trims_surrounding_whitespace(
    raw: str, expected: str
) -> None:
    assert validate_description(raw) == expected


@pytest.mark.parametrize(
    "text",
    [
        pytest.param(
            "Uberhitzung der Pumpe - Fehler 42",
            id="ascii-transliterated",
        ),
        pytest.param(
            "Überhitzung der Pumpe – Fehler 42",
            id="german-with-en-dash",
        ),
        pytest.param("数据库连接失败", id="chinese"),
        pytest.param("Ошибка сети: таймаут", id="russian"),
        pytest.param("Καθυστέρηση δικτύου — σφάλμα", id="greek"),
        pytest.param("مضخة ٣ فشلت", id="arabic-with-digit"),
        pytest.param("Température élevée (capteur nº 7)", id="french"),
        pytest.param("日本語", id="japanese"),
        pytest.param("١٢٣", id="unicode-digits-only"),
    ],
)
def test_validate_description_supports_unicode(text: str) -> None:
    assert validate_description(text) == text


def test_validate_description_trims_unicode_text() -> None:
    raw = "  Überhitzung der Pumpe – Fehler 42\n"
    assert validate_description(raw) == "Überhitzung der Pumpe – Fehler 42"


def test_validate_description_preserves_multiline_text() -> None:
    raw = (
        "  Database replication lag detected.\n"
        "Replica: db-02\n"
        "\tLag: 42s\n"
    )
    expected = (
        "Database replication lag detected.\n"
        "Replica: db-02\n"
        "\tLag: 42s"
    )
    assert validate_description(raw) == expected


def test_internal_whitespace_and_punctuation_are_preserved() -> None:
    text = "Error:  disk /dev/sda failed;\t(retry=3)\nSee log."
    assert validate_description(text) == text


# ---------------------------------------------------------------------------
# Empty and whitespace-only input
# ---------------------------------------------------------------------------


def test_validate_description_rejects_empty_string() -> None:
    with pytest.raises(
        EmptyDescriptionError, match="must not be empty"
    ) as exc_info:
        validate_description("")
    assert isinstance(exc_info.value, DescriptionValidationError)


@pytest.mark.parametrize(
    "whitespace",
    [
        pytest.param(" ", id="space"),
        pytest.param("   ", id="spaces"),
        pytest.param("\t", id="tab"),
        pytest.param("\n", id="newline"),
        pytest.param("\r\n", id="crlf"),
        pytest.param(" \t\n\r ", id="mixed-whitespace"),
        pytest.param("\u00a0\u2003", id="unicode-whitespace"),
    ],
)
def test_validate_description_rejects_whitespace_only_strings(
    whitespace: str,
) -> None:
    with pytest.raises(EmptyDescriptionError, match="only whitespace"):
        validate_description(whitespace)


# ---------------------------------------------------------------------------
# Non-string input
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "value",
    [
        pytest.param(123, id="integer"),
        pytest.param(0, id="zero"),
        pytest.param(3.14, id="float"),
        pytest.param(None, id="none"),
        pytest.param(True, id="boolean"),
        pytest.param(b"disk failure", id="bytes"),
        pytest.param(["disk failure"], id="list"),
        pytest.param(("disk failure",), id="tuple"),
        pytest.param({"description": "disk failure"}, id="dict"),
        pytest.param({"disk failure"}, id="set"),
        pytest.param(object(), id="object"),
    ],
)
def test_validate_description_rejects_non_string_input(value: object) -> None:
    with pytest.raises(TypeError, match="description must be a str"):
        validate_description(value)  # type: ignore[arg-type]


def test_validate_description_integer_error_names_the_received_type() -> None:
    with pytest.raises(TypeError, match="description must be a str, got int"):
        validate_description(42)  # type: ignore[arg-type]


def test_validate_description_none_error_names_the_received_type() -> None:
    with pytest.raises(
        TypeError, match="description must be a str, got NoneType"
    ):
        validate_description(None)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Punctuation-only input
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        pytest.param("!!!", id="exclamation-marks"),
        pytest.param("...", id="dots"),
        pytest.param("--- ??? ---", id="mixed-punctuation"),
        pytest.param("()[]{}", id="brackets"),
        pytest.param("@#$%^&*", id="symbols"),
        pytest.param("…", id="ellipsis"),
        pytest.param("😀🚨", id="emoji"),
    ],
)
def test_validate_description_rejects_non_alphanumeric(text: str) -> None:
    with pytest.raises(NonAlphanumericDescriptionError, match="alphanumeric"):
        validate_description(text)


def test_validate_description_accepts_alphanumerics_with_punctuation() -> None:
    text = "ERR-503: disk-0!"
    assert validate_description(text) == text


# ---------------------------------------------------------------------------
# Length limits
# ---------------------------------------------------------------------------


def test_maximum_description_length_is_ten_thousand_characters() -> None:
    assert MAX_DESCRIPTION_LENGTH == 10_000


def test_validate_description_accepts_text_at_maximum_length() -> None:
    text = "a" * MAX_DESCRIPTION_LENGTH
    assert validate_description(text) == text


def test_max_length_with_surrounding_whitespace_is_accepted() -> None:
    text = "a" * MAX_DESCRIPTION_LENGTH
    result = validate_description(f"  \n{text}\t ")
    assert result == text
    assert len(result) == MAX_DESCRIPTION_LENGTH


def test_validate_description_rejects_text_exceeding_maximum_length() -> None:
    text = "a" * (MAX_DESCRIPTION_LENGTH + 1)
    with pytest.raises(DescriptionTooLongError, match="10,000") as exc_info:
        validate_description(text)
    assert "10,001" in str(exc_info.value)


def test_validate_description_rejects_padded_overlength_text() -> None:
    text = " " * 5 + "b" * (MAX_DESCRIPTION_LENGTH + 1) + " " * 5
    with pytest.raises(DescriptionTooLongError):
        validate_description(text)


def test_length_error_message_does_not_echo_the_description() -> None:
    text = "x" * (MAX_DESCRIPTION_LENGTH + 1)
    with pytest.raises(DescriptionTooLongError) as exc_info:
        validate_description(text)
    assert text not in str(exc_info.value)


# ---------------------------------------------------------------------------
# Exception hierarchy
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "exception_type",
    [
        EmptyDescriptionError,
        DescriptionTooLongError,
        NonAlphanumericDescriptionError,
    ],
)
def test_content_validation_errors_are_value_errors(
    exception_type: type[DescriptionValidationError],
) -> None:
    assert issubclass(exception_type, DescriptionValidationError)
    assert issubclass(exception_type, ValueError)
