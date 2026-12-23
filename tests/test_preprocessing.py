"""Tests for FUCK™ preprocessing."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import FrozenInstanceError, fields

import pytest

import fuckkit
from fuckkit import (
    DEFAULT_STOPWORDS,
    MAX_DESCRIPTION_LENGTH,
    DescriptionTooLongError,
    EmptyDescriptionError,
    FailureRecord,
    NonAlphanumericDescriptionError,
    PreprocessingResult,
    extract_keywords,
    normalize_description,
    preprocess,
    tokenize,
)
from fuckkit import preprocessing as preprocessing_module
from fuckkit.preprocessing import (
    PreprocessingResult as ModulePreprocessingResult,
)

PREPROCESSING_OPERATIONS = [
    pytest.param(normalize_description, id="normalize"),
    pytest.param(tokenize, id="tokenize"),
    pytest.param(preprocess, id="preprocess"),
]


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def test_package_exports_preprocessing_api() -> None:
    assert PreprocessingResult is ModulePreprocessingResult
    assert fuckkit.preprocessing is preprocessing_module
    assert fuckkit.normalize_description is normalize_description
    assert fuckkit.tokenize is tokenize
    assert fuckkit.extract_keywords is extract_keywords
    assert fuckkit.preprocess is preprocess
    assert fuckkit.DEFAULT_STOPWORDS is DEFAULT_STOPWORDS


# ---------------------------------------------------------------------------
# Normalization
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        pytest.param("Disk failure", "Disk failure", id="single-spaces"),
        pytest.param("  Disk failure  ", "Disk failure", id="surrounding"),
        pytest.param(
            "Disk    failure", "Disk failure", id="repeated-spaces"
        ),
        pytest.param("Disk\tfailure", "Disk failure", id="tab"),
        pytest.param("Disk\nfailure", "Disk failure", id="newline"),
        pytest.param("Disk\r\nfailure", "Disk failure", id="crlf"),
        pytest.param(
            " \t Disk \n\n failure \r\n ",
            "Disk failure",
            id="mixed-whitespace",
        ),
        pytest.param(
            "Disk\u00a0failure\u3000again",
            "Disk failure again",
            id="unicode-whitespace",
        ),
    ],
)
def test_normalize_description_handles_whitespace(
    raw: str, expected: str
) -> None:
    assert normalize_description(raw) == expected


def test_normalize_description_preserves_case_and_technical_content() -> None:
    raw = (
        "  ERR_CONNECTION_RESET: HTTP 404 on 10.0.0.1; "
        "SQLSTATE[08006] timeout=5000ms v2.0\n"
        "NullPointerException in HTTPServer @ 92 °C (code=5) — retry!  "
    )
    expected = (
        "ERR_CONNECTION_RESET: HTTP 404 on 10.0.0.1; "
        "SQLSTATE[08006] timeout=5000ms v2.0 "
        "NullPointerException in HTTPServer @ 92 °C (code=5) — retry!"
    )
    assert normalize_description(raw) == expected


def test_normalize_description_collapses_newlines_and_tabs() -> None:
    raw = "  Line one.\n\tLine two.\r\n\nLine three.  "
    assert normalize_description(raw) == "Line one. Line two. Line three."


def test_normalize_description_is_idempotent() -> None:
    raw = "  Disk\t\tfailure\n\nreported  "
    normalized = normalize_description(raw)
    assert normalize_description(normalized) == normalized


# ---------------------------------------------------------------------------
# Tokenization
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        pytest.param("HTTP 404", ("HTTP", "404"), id="http-status"),
        pytest.param(
            "ERR_CONNECTION_RESET",
            ("ERR_CONNECTION_RESET",),
            id="screaming-snake-case",
        ),
        pytest.param(
            "SQLSTATE[08006]",
            ("SQLSTATE[08006]",),
            id="bracketed-sqlstate",
        ),
        pytest.param(
            "NullPointerException",
            ("NullPointerException",),
            id="camel-case",
        ),
        pytest.param("v2.0", ("v2.0",), id="version"),
        pytest.param("10.0.0.1", ("10.0.0.1",), id="ipv4-address"),
        pytest.param(
            "timeout=5000ms",
            ("timeout=5000ms",),
            id="key-value-with-unit",
        ),
        pytest.param(
            "connection refused",
            ("connection", "refused"),
            id="plain-phrase",
        ),
    ],
)
def test_tokenize_preserves_technical_information(
    text: str, expected: tuple[str, ...]
) -> None:
    assert tokenize(text) == expected


def test_tokenize_extracts_tokens_in_order() -> None:
    text = "  Database connection refused after 3 retries.  "
    assert tokenize(text) == (
        "Database",
        "connection",
        "refused",
        "after",
        "3",
        "retries",
    )


def test_tokenize_handles_newlines_tabs_and_repeated_spaces() -> None:
    text = "  Disk\tfailure\n\nreported   (code 5)\r\n"
    assert tokenize(text) == ("Disk", "failure", "reported", "code", "5")


def test_tokenize_handles_mixed_technical_sentence() -> None:
    text = (
        "Database connection refused after 3 retries "
        "(timeout=5000ms); SQLSTATE[08006] on 10.0.0.1:5432."
    )
    assert tokenize(text) == (
        "Database",
        "connection",
        "refused",
        "after",
        "3",
        "retries",
        "timeout=5000ms",
        "SQLSTATE[08006]",
        "on",
        "10.0.0.1:5432",
    )


def test_tokenize_discards_separating_punctuation() -> None:
    text = "Error: (code 5), 'disk-0' — /dev/sda failed; I/O error! 50%"
    assert tokenize(text) == (
        "Error",
        "code",
        "5",
        "disk-0",
        "/dev/sda",
        "failed",
        "I/O",
        "error",
        "50",
    )


def test_tokenize_preserves_mixed_case_terms() -> None:
    text = "NullPointerException in HTTPServer using SQLAlchemy on iOS"
    assert tokenize(text) == (
        "NullPointerException",
        "in",
        "HTTPServer",
        "using",
        "SQLAlchemy",
        "on",
        "iOS",
    )


def test_tokenize_preserves_numeric_information() -> None:
    text = "Retry 3 at 12:30:05; temp=92.5; 404; 0x1F; 5000ms"
    assert tokenize(text) == (
        "Retry",
        "3",
        "at",
        "12:30:05",
        "temp=92.5",
        "404",
        "0x1F",
        "5000ms",
    )


def test_tokenize_handles_brackets_and_identifiers() -> None:
    text = (
        "[ERROR] SQLSTATE[08006] arr[0][1] (retry=3) "
        "/var/log/syslog HTTP/1.1 v2.0.1 2024-12-23 "
        "user@example.com"
    )
    assert tokenize(text) == (
        "ERROR",
        "SQLSTATE[08006]",
        "arr[0][1]",
        "retry=3",
        "/var/log/syslog",
        "HTTP/1.1",
        "v2.0.1",
        "2024-12-23",
        "user@example.com",
    )


def test_tokenize_preserves_unicode_terms() -> None:
    text = "  Überhitzung der Pumpe – Fehler 42\n错误代码 E-503"
    assert tokenize(text) == (
        "Überhitzung",
        "der",
        "Pumpe",
        "Fehler",
        "42",
        "错误代码",
        "E-503",
    )


def test_tokenize_returns_tuple() -> None:
    tokens = tokenize("Disk failure")
    assert isinstance(tokens, tuple)
    assert tokens == ("Disk", "failure")


# ---------------------------------------------------------------------------
# Keyword extraction
# ---------------------------------------------------------------------------


def test_extract_keywords_filters_default_stopwords() -> None:
    tokens = tokenize(
        "The disk in the server is not responding and the "
        "I/O timeout=5000ms remains."
    )
    assert extract_keywords(tokens) == (
        "disk",
        "server",
        "not",
        "responding",
        "I/O",
        "timeout=5000ms",
        "remains",
    )


def test_extract_keywords_matches_stopwords_case_insensitively() -> None:
    tokens = ("The", "Disk", "IS", "the", "FAILURE", "and", "Failure")
    assert extract_keywords(tokens) == ("Disk", "FAILURE")


def test_default_stopwords_keep_domain_and_negative_terms() -> None:
    assert isinstance(DEFAULT_STOPWORDS, frozenset)
    assert {"the", "and", "is", "in"} <= DEFAULT_STOPWORDS
    for word in ("error", "failure", "timeout", "not", "no", "after"):
        assert word not in DEFAULT_STOPWORDS


def test_extract_keywords_keeps_technical_information() -> None:
    tokens = tokenize(
        "ERR_CONNECTION_RESET: HTTP 404 from 10.0.0.1 after 3 retries "
        "with timeout=5000ms (SQLSTATE[08006])."
    )
    assert extract_keywords(tokens) == (
        "ERR_CONNECTION_RESET",
        "HTTP",
        "404",
        "10.0.0.1",
        "after",
        "3",
        "retries",
        "timeout=5000ms",
        "SQLSTATE[08006]",
    )


def test_extract_keywords_deduplicates_keeping_first_spelling() -> None:
    tokens = (
        "timeout", "Disk", "TIMEOUT", "disk",
        "3", "3", "ERROR", "error",
    )
    assert extract_keywords(tokens) == (
        "timeout",
        "Disk",
        "3",
        "ERROR",
    )


def test_extract_keywords_custom_stopwords_replace_defaults() -> None:
    tokens = ("the", "disk", "failure", "ERROR")
    keywords = extract_keywords(tokens, stopwords=["DISK", "error"])
    assert keywords == ("the", "failure")


def test_extract_keywords_empty_stopwords_disables_filtering() -> None:
    tokens = ("The", "disk", "is", "full")
    assert extract_keywords(tokens, stopwords=()) == tokens


def test_extract_keywords_accepts_stopword_iterator() -> None:
    tokens = ("disk", "network", "error")
    stopwords = (word for word in ("NETWORK",))
    assert extract_keywords(tokens, stopwords=stopwords) == (
        "disk",
        "error",
    )


def test_extract_keywords_skips_tokens_without_alphanumerics() -> None:
    tokens = ("!!!", "---", "disk", "...", "404", "   ", "error")
    assert extract_keywords(tokens) == ("disk", "404", "error")


def test_extract_keywords_strips_surrounding_token_whitespace() -> None:
    tokens = ["  disk  ", "\terror\n", "  "]
    assert extract_keywords(tokens) == ("disk", "error")


def test_extract_keywords_returns_empty_tuple_when_all_are_stopwords() -> None:
    assert extract_keywords(("The", "is", "and")) == ()


def test_extract_keywords_rejects_single_string_stopwords() -> None:
    with pytest.raises(TypeError, match="iterable of strings"):
        extract_keywords(
            ["disk"],
            stopwords="disk",  # type: ignore[arg-type]
        )


def test_extract_keywords_rejects_non_string_stopword() -> None:
    with pytest.raises(TypeError, match="only strings"):
        extract_keywords(
            ["disk"],
            stopwords=[42],  # type: ignore[list-item]
        )


def test_extract_keywords_rejects_non_string_token() -> None:
    with pytest.raises(TypeError, match="only strings"):
        extract_keywords(["disk", 42])  # type: ignore[list-item]


def test_extract_keywords_rejects_single_string_tokens() -> None:
    with pytest.raises(TypeError, match="not a single string"):
        extract_keywords("disk failure")  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Preprocessing result and orchestration
# ---------------------------------------------------------------------------


def test_preprocess_returns_structured_result() -> None:
    raw = "  Database   connection\trefused after 3 retries.\n"
    result = preprocess(raw)

    assert isinstance(result, PreprocessingResult)
    assert result.original_description == raw
    assert result.validated_description == (
        "Database   connection\trefused after 3 retries."
    )
    assert result.normalized_description == (
        "Database connection refused after 3 retries."
    )
    assert result.tokens == (
        "Database",
        "connection",
        "refused",
        "after",
        "3",
        "retries",
    )
    assert result.keywords == result.tokens


def test_preprocess_separates_tokens_from_keywords() -> None:
    raw = (
        "  The HTTP server returned 404 on 10.0.0.1 and "
        "SQLSTATE[08006] is in the log.\n"
    )
    result = preprocess(raw)

    assert result.normalized_description == (
        "The HTTP server returned 404 on 10.0.0.1 and "
        "SQLSTATE[08006] is in the log."
    )
    assert result.tokens == (
        "The",
        "HTTP",
        "server",
        "returned",
        "404",
        "on",
        "10.0.0.1",
        "and",
        "SQLSTATE[08006]",
        "is",
        "in",
        "the",
        "log",
    )
    assert result.keywords == (
        "HTTP",
        "server",
        "returned",
        "404",
        "10.0.0.1",
        "SQLSTATE[08006]",
        "log",
    )


def test_preprocess_keeps_all_text_forms_for_clean_input() -> None:
    text = "Disk failure"
    result = preprocess(text)

    assert result.original_description == text
    assert result.validated_description == text
    assert result.normalized_description == text


def test_preprocess_accepts_custom_stopwords() -> None:
    result = preprocess("The disk is full", stopwords={"full"})

    assert result.tokens == ("The", "disk", "is", "full")
    assert result.keywords == ("The", "disk", "is")


def test_preprocess_with_empty_stopwords_keeps_all_tokens() -> None:
    result = preprocess("The disk is full", stopwords=set())

    assert result.keywords == result.tokens


def test_preprocess_handles_single_numeric_token() -> None:
    result = preprocess("404")

    assert result.tokens == ("404",)
    assert result.keywords == ("404",)


def test_preprocess_accepts_failure_record_without_modification() -> None:
    raw = "  Pump P-17   overheated after 3 retries.\n"
    record = FailureRecord.from_description(raw)

    from_record = preprocess(record)
    from_text = preprocess(raw)

    assert from_record == from_text
    assert from_record.original_description == raw
    assert from_record.validated_description == (
        "Pump P-17   overheated after 3 retries."
    )
    assert from_record.normalized_description == (
        "Pump P-17 overheated after 3 retries."
    )
    assert from_record.tokens == (
        "Pump",
        "P-17",
        "overheated",
        "after",
        "3",
        "retries",
    )
    assert record.original_description == raw
    assert record.validated_description == (
        "Pump P-17   overheated after 3 retries."
    )


def test_preprocessing_result_fields_match_contract() -> None:
    assert [field.name for field in fields(PreprocessingResult)] == [
        "original_description",
        "validated_description",
        "normalized_description",
        "tokens",
        "keywords",
    ]


def test_preprocessing_result_is_immutable() -> None:
    result = preprocess("Disk failure")
    assert isinstance(result.tokens, tuple)
    assert isinstance(result.keywords, tuple)

    with pytest.raises(FrozenInstanceError):
        result.keywords = ()  # type: ignore[misc]

    assert result.keywords == ("Disk", "failure")


def test_preprocessing_is_deterministic() -> None:
    raw = "  The   ERR_CONNECTION_RESET on 10.0.0.1; retry=3.\n"

    first = preprocess(raw)
    second = preprocess(raw)

    assert first == second
    assert first.tokens == second.tokens
    assert first.keywords == second.keywords
    assert tokenize(raw) == tokenize(raw)
    assert normalize_description(raw) == normalize_description(raw)


# ---------------------------------------------------------------------------
# Invalid input and error propagation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "exception_type"),
    [
        pytest.param("", EmptyDescriptionError, id="empty"),
        pytest.param(
            " \t\n ", EmptyDescriptionError, id="whitespace-only"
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
@pytest.mark.parametrize("operation", PREPROCESSING_OPERATIONS)
def test_preprocessing_operations_reject_invalid_descriptions(
    raw: str,
    exception_type: type[Exception],
    operation: Callable[[str], object],
) -> None:
    with pytest.raises(exception_type):
        operation(raw)


@pytest.mark.parametrize(
    ("operation", "message"),
    [
        pytest.param(
            normalize_description,
            "description must be a str",
            id="normalize",
        ),
        pytest.param(
            tokenize,
            "description must be a str",
            id="tokenize",
        ),
        pytest.param(
            preprocess,
            "source must be a str or FailureRecord",
            id="preprocess",
        ),
    ],
)
@pytest.mark.parametrize(
    "value",
    [
        pytest.param(123, id="integer"),
        pytest.param(None, id="none"),
        pytest.param(3.14, id="float"),
        pytest.param(b"disk failure", id="bytes"),
        pytest.param(["disk failure"], id="list"),
    ],
)
def test_preprocessing_operations_reject_non_string_input(
    operation: Callable[[object], object],
    message: str,
    value: object,
) -> None:
    with pytest.raises(TypeError, match=message):
        operation(value)


@pytest.mark.parametrize(
    ("validated", "exception_type"),
    [
        pytest.param("", EmptyDescriptionError, id="empty"),
        pytest.param(
            "   \t\n", EmptyDescriptionError, id="whitespace-only"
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
def test_preprocess_rejects_invalid_record_contents(
    validated: str, exception_type: type[Exception]
) -> None:
    record = FailureRecord(
        original_description="original text",
        validated_description=validated,
    )
    with pytest.raises(exception_type):
        preprocess(record)


@pytest.mark.parametrize(
    ("source", "type_name"),
    [
        pytest.param(123, "int", id="integer"),
        pytest.param(None, "NoneType", id="none"),
        pytest.param(3.14, "float", id="float"),
        pytest.param(b"disk failure", "bytes", id="bytes"),
        pytest.param(["disk failure"], "list", id="list"),
    ],
)
def test_preprocess_rejects_unsupported_source_type(
    source: object, type_name: str
) -> None:
    with pytest.raises(
        TypeError,
        match=(
            f"source must be a str or FailureRecord, got {type_name}"
        ),
    ):
        preprocess(source)  # type: ignore[arg-type]


def test_preprocess_accepts_description_at_maximum_length() -> None:
    text = "a" * MAX_DESCRIPTION_LENGTH
    result = preprocess(text)

    assert result.normalized_description == text
    assert result.tokens == (text,)
    assert result.keywords == (text,)
