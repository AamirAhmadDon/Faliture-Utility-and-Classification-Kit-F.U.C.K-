"""Deterministic preprocessing and structuring for FUCK™.

This module turns validated failure descriptions into structured
representations for later rule-based and machine-learning stages:

1. Normalization collapses runs of whitespace into single spaces.
2. Tokenization extracts meaningful tokens while retaining technical
   identifiers, error codes, numbers, and mixed-case terms.
3. Keyword extraction removes stopwords and duplicates in a simple,
   explainable way.

Original and validated descriptions are never modified. No third-party NLP
or machine-learning libraries are used.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Final

from .models import FailureRecord
from .validation import validate_description

__all__ = [
    "DEFAULT_STOPWORDS",
    "PreprocessingResult",
    "extract_keywords",
    "normalize_description",
    "preprocess",
    "tokenize",
]

DEFAULT_STOPWORDS: Final[frozenset[str]] = frozenset(
    {
        # Articles, determiners, and demonstratives
        "a", "an", "the", "this", "that", "these", "those",
        # Coordinating conjunctions
        "and", "or", "but", "nor", "so", "yet",
        # Common prepositions
        "of", "to", "in", "on", "at", "by", "for", "with", "from", "as",
        # Forms of be, have, and do
        "is", "am", "are", "was", "were", "be", "been", "being",
        "have", "has", "had", "do", "does", "did",
        # Pronouns
        "i", "me", "my", "mine", "we", "us", "our", "ours",
        "you", "your", "yours", "he", "him", "his",
        "she", "her", "hers", "it", "its",
        "they", "them", "their", "theirs",
        # Existentials and common adverbs
        "there", "here", "then", "than",
    }
)
"""Modest set of common English function words excluded from keywords.

Domain terms (such as ``error``, ``failure``, and ``timeout``), negations
(such as ``not`` and ``no``), numbers, and technical identifiers are
deliberately not included.
"""

# A token is an alphanumeric run, optionally preceded by "/" for paths and
# joined internally by technical connectors or bracketed alphanumeric
# segments (for example "timeout=5000ms", "10.0.0.1", "SQLSTATE[08006]").
_TOKEN_PATTERN: Final[re.Pattern[str]] = re.compile(
    r"/?[^\W_]+(?:\[[^\W_]+\]|[._\-/:@+=][^\W_]+)*"
)


@dataclass(frozen=True, slots=True)
class PreprocessingResult:
    """Immutable structured output of preprocessing a failure description.

    Attributes:
        original_description: The description exactly as supplied by the
            caller, including any surrounding whitespace.
        validated_description: The description after validation, with
            surrounding whitespace trimmed.
        normalized_description: The validated description with every run of
            whitespace collapsed into a single space.
        tokens: Tokens extracted from the normalized description, in order of
            appearance.
        keywords: Keywords selected from ``tokens`` in first-occurrence order,
            without stopwords or case-insensitive duplicates.
    """

    original_description: str
    validated_description: str
    normalized_description: str
    tokens: tuple[str, ...]
    keywords: tuple[str, ...]


def _normalize_validated(validated: str) -> str:
    """Collapse runs of whitespace in an already validated description."""
    return " ".join(validated.split())


def _tokenize_normalized(normalized: str) -> tuple[str, ...]:
    """Extract tokens from an already normalized description."""
    return tuple(_TOKEN_PATTERN.findall(normalized))


def _resolve_stopwords(stopwords: Iterable[str] | None) -> frozenset[str]:
    """Return stopwords normalized for case-insensitive matching."""
    if stopwords is None:
        return DEFAULT_STOPWORDS
    if isinstance(stopwords, str):
        raise TypeError(
            "stopwords must be an iterable of strings, not a single string"
        )

    normalized: set[str] = set()
    for word in stopwords:
        if not isinstance(word, str):
            raise TypeError(
                "stopwords must contain only strings, got "
                f"{type(word).__name__}"
            )
        normalized.add(word.casefold())
    return frozenset(normalized)


def normalize_description(description: str) -> str:
    """Validate a description and collapse all whitespace runs to spaces.

    Leading and trailing whitespace is removed, and each internal run of
    whitespace (spaces, tabs, newlines, and other Unicode whitespace) becomes
    a single ASCII space. Every non-whitespace character is preserved
    unchanged: case, punctuation, numbers, identifiers, and technical symbols
    are not lowercased, replaced, or removed.

    The input is validated with
    :func:`fuckkit.validation.validate_description` first, so invalid input
    raises the same exceptions as validation. The operation is deterministic
    and idempotent.

    Args:
        description: Failure description to normalize.

    Returns:
        The normalized description.

    Raises:
        TypeError: If ``description`` is not a string.
        DescriptionValidationError: If ``description`` fails validation.
    """
    return _normalize_validated(validate_description(description))


def tokenize(description: str) -> tuple[str, ...]:
    """Extract tokens from a failure description.

    The description is validated and normalized before tokenization. Tokens
    preserve letter case and keep common technical connectors inside a token:
    underscores, dots, hyphens, slashes, colons, at signs, plus signs, equals
    signs, and bracketed segments such as ``[08006]``. A leading slash is kept
    for paths such as ``/dev/sda``. Separating punctuation around a token (for
    example ``(code 5),``) is discarded.

    This is a lightweight lexical tokenizer, not a parser: tokens are maximal
    runs of alphanumeric characters joined by the connectors listed above.

    Args:
        description: Failure description to tokenize.

    Returns:
        An immutable tuple of tokens in order of appearance.

    Raises:
        TypeError: If ``description`` is not a string.
        DescriptionValidationError: If ``description`` fails validation.
    """
    return _tokenize_normalized(normalize_description(description))


def extract_keywords(
    tokens: Iterable[str],
    *,
    stopwords: Iterable[str] | None = None,
) -> tuple[str, ...]:
    """Select keywords from tokens using a simple stopword filter.

    Tokens are processed in order. Surrounding whitespace is stripped, tokens
    containing no alphanumeric characters are skipped, stopwords are removed
    (matched case-insensitively), and duplicates are removed
    case-insensitively so the first spelling is kept. Numbers, identifiers,
    and technical terms are kept unless explicitly listed as stopwords.

    Args:
        tokens: Tokens to filter, typically from :func:`tokenize` or
            :attr:`PreprocessingResult.tokens`.
        stopwords: Optional iterable of stopwords matched case-insensitively.
            When provided, it replaces :data:`DEFAULT_STOPWORDS`; pass an empty
            collection to disable stopword filtering.

    Returns:
        An immutable tuple of keywords in first-occurrence order.

    Raises:
        TypeError: If ``tokens`` is a single string or contains a
            non-string, if ``stopwords`` is a single string, or if
            ``stopwords`` contains a non-string.
    """
    if isinstance(tokens, str):
        raise TypeError(
            "tokens must be an iterable of strings, not a single string"
        )
    blocked = _resolve_stopwords(stopwords)
    keywords: list[str] = []
    seen: set[str] = set()

    for token in tokens:
        if not isinstance(token, str):
            raise TypeError(
                "tokens must contain only strings, got "
                f"{type(token).__name__}"
            )
        candidate = token.strip()
        if not candidate or not any(
            character.isalnum() for character in candidate
        ):
            continue
        key = candidate.casefold()
        if key in blocked or key in seen:
            continue
        seen.add(key)
        keywords.append(candidate)

    return tuple(keywords)


def _casefolded_keywords(source: str | FailureRecord) -> tuple[str, ...]:
    """Return preprocessing keywords case-folded for feature learning."""
    result = preprocess(source)
    return tuple(keyword.casefold() for keyword in result.keywords)


def preprocess(
    source: str | FailureRecord,
    *,
    stopwords: Iterable[str] | None = None,
) -> PreprocessingResult:
    """Validate and preprocess a failure description or record.

    This is the main preprocessing entry point. It accepts either a failure
    description string (raw or already validated) or a
    :class:`fuckkit.models.FailureRecord`. Strings are validated with
    :func:`fuckkit.validation.validate_description`. For a record, the
    original description is preserved verbatim and the record's validated
    description is re-validated. The input is never modified.

    Args:
        source: Failure description string or :class:`FailureRecord` to
            preprocess.
        stopwords: Optional iterable of stopwords for :func:`extract_keywords`.
            When provided, it replaces :data:`DEFAULT_STOPWORDS`.

    Returns:
        An immutable :class:`PreprocessingResult` containing the original,
        validated, and normalized descriptions, the tokens, and the keywords.

    Raises:
        TypeError: If ``source`` is neither a string nor a ``FailureRecord``,
            or if ``stopwords`` is invalid.
        DescriptionValidationError: If the description fails validation.
    """
    if isinstance(source, FailureRecord):
        original = source.original_description
        validated = validate_description(source.validated_description)
    elif isinstance(source, str):
        original = source
        validated = validate_description(source)
    else:
        raise TypeError(
            "source must be a str or FailureRecord, got "
            f"{type(source).__name__}"
        )

    normalized = _normalize_validated(validated)
    tokens = _tokenize_normalized(normalized)
    keywords = extract_keywords(tokens, stopwords=stopwords)

    return PreprocessingResult(
        original_description=original,
        validated_description=validated,
        normalized_description=normalized,
        tokens=tokens,
        keywords=keywords,
    )
