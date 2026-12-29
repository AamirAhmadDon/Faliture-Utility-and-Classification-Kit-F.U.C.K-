"""Tests for ML feature extraction over existing preprocessing."""

from __future__ import annotations

import pytest

from fuckkit import (
    DescriptionTooLongError,
    EmptyDescriptionError,
    FailureRecord,
    NonAlphanumericDescriptionError,
    extract_feature_tokens,
    preprocess,
)


def test_feature_tokens_preserve_technical_tokens() -> None:
    text = (
        "HTTP 404 ERR_CONNECTION_RESET SQLSTATE[08006] "
        "NullPointerException timeout=5000ms 10.0.0.1"
    )

    tokens = extract_feature_tokens(text)

    assert tokens == (
        "http",
        "404",
        "err_connection_reset",
        "sqlstate[08006]",
        "nullpointerexception",
        "timeout=5000ms",
        "10.0.0.1",
    )
    assert len(tokens) == 7


def test_feature_tokens_casefold_whole_tokens_and_keep_identifiers() -> None:
    tokens = extract_feature_tokens(
        "Timeout TIMEOUT timeout=5000ms 10.0.0.1 HTTP 404"
    )

    assert tokens == (
        "timeout",
        "timeout=5000ms",
        "10.0.0.1",
        "http",
        "404",
    )


def test_feature_tokens_match_preprocessing_keywords_casefolded() -> None:
    text = "  SQLSTATE[08006] on 10.0.0.1 after ERR_CONNECTION_RESET\n"

    expected = tuple(
        keyword.casefold() for keyword in preprocess(text).keywords
    )
    assert extract_feature_tokens(text) == expected


def test_feature_tokens_filter_stopwords_through_preprocessing() -> None:
    tokens = extract_feature_tokens(
        "The database connection was refused on port 5432"
    )

    assert tokens == ("database", "connection", "refused", "port", "5432")


def test_feature_tokens_accept_failure_record() -> None:
    raw = "  HTTP 404 on 10.0.0.1  \n"
    record = FailureRecord.from_description(raw)

    assert extract_feature_tokens(record) == ("http", "404", "10.0.0.1")

    direct = FailureRecord(
        original_description="raw",
        validated_description=" SQLSTATE[08006] ",
    )
    assert extract_feature_tokens(direct) == ("sqlstate[08006]",)


@pytest.mark.parametrize(
    ("source", "error_type"),
    [
        ("", EmptyDescriptionError),
        ("   \n\t", EmptyDescriptionError),
        ("!!! --- ???", NonAlphanumericDescriptionError),
        ("a" * 10_001, DescriptionTooLongError),
        (123, TypeError),
        (None, TypeError),
        ({"description": "timeout"}, TypeError),
    ],
)
def test_feature_tokens_reject_invalid_inputs(
    source: object,
    error_type: type[Exception],
) -> None:
    with pytest.raises(error_type):
        extract_feature_tokens(source)  # type: ignore[arg-type]
