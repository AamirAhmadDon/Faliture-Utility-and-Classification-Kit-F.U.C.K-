# FUCK™ — Failure Understanding & Classification Kit

**FUCK™** (full name: **Failure Understanding & Classification Kit**) is a general-purpose, modular failure analysis toolkit.

Its long-term objective is to accept failure information from different domains — software, infrastructure, industrial systems, networks, databases, and other systems — understand the supplied information, classify failures, identify anomalies, and eventually provide evidence-based explanations.

> **Development status:** Part I, Sprints 1–3 are implemented: the package foundation, the `FailureRecord` data model and input validation, and deterministic preprocessing (normalization, tokenization, keyword extraction, and `PreprocessingResult`). Classification, anomaly detection, machine learning, root-cause analysis, and explanations are **not** implemented yet.

## Table of Contents

- [Project Overview](#project-overview)
- [Long-Term Objectives](#long-term-objectives)
- [Current Development Status](#current-development-status)
- [Architecture Direction](#architecture-direction)
- [Technology Choices](#technology-choices)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Running the Tests](#running-the-tests)
- [Usage](#usage)
- [Preprocessing](#preprocessing)
- [Input Constraints](#input-constraints)
- [Current Limitations](#current-limitations)
- [Planned Development Roadmap](#planned-development-roadmap)

## Project Overview

FUCK™ is designed around a **hybrid** analysis approach:

- **Rule-based analysis** for deterministic, explainable checks.
- **Machine learning-based analysis** for pattern recognition where rules are insufficient.
- **Evidence-based explanations** that connect outcomes back to the supplied failure information.

The current scope is deliberately limited to Part I, Sprints 1–3. The toolkit can validate raw failure descriptions, preserve the original and validated text in an immutable `FailureRecord`, and transform descriptions into deterministic normalized text, tokens, and keywords via an immutable `PreprocessingResult`. Later analysis stages build on this foundation; they are not implemented yet.

## Long-Term Objectives

- Accept failure information from varied domains and systems.
- Validate, preprocess, and structure raw failure descriptions into consistent representations.
- Classify failures and identify anomalies using hybrid rule-based and machine learning methods.
- Provide evidence-based explanations for analysis outcomes.

## Current Development Status

| Area | Part / Sprint | Status |
| --- | --- | --- |
| Project foundation, packaging, test setup | Part I — Sprint 1 | Implemented |
| `FailureRecord` data model and input validation | Part I — Sprint 2 | Implemented |
| Preprocessing and structuring | Part I — Sprint 3 | Implemented |
| Failure classification, anomaly detection, ML analysis, explanations | Later parts | Not started |

Current version: **0.1.0** (pre-alpha).

## Architecture Direction

Responsibilities are separated by module so that later sprints can extend the toolkit without concentrating logic in one place:

| Module | Responsibility |
| --- | --- |
| `fuckkit.models` | Structured data representation (`FailureRecord`). |
| `fuckkit.validation` | Input validation and validation exceptions. |
| `fuckkit.preprocessing` | Deterministic normalization, tokenization, keyword extraction, and `PreprocessingResult`. |
| `fuckkit.cli` | Reserved for future CLI functionality; only a placeholder `main` entry point exists. |

Dependencies flow in one direction: `validation` has no internal dependencies, `models` uses `validation`, and `preprocessing` uses both `models` and `validation`. Nothing imports `preprocessing` back into `models`, so there are no circular imports. Preprocessing integrates with `FailureRecord` by accepting it in `preprocess(record)`; `FailureRecord` itself is unchanged from Sprint 2.

The `fuck` console script entry point is registered in `pyproject.toml` and points to `fuckkit.cli:main`. It currently prints a notice that the CLI is not implemented yet.

## Technology Choices

- **Python 3.11+** as the minimum supported Python version.
- **Standard library only** for runtime; there are no third-party runtime dependencies.
- **dataclasses** for the immutable `FailureRecord` and `PreprocessingResult` models.
- **Regular expressions** (`re` from the standard library) for lightweight tokenization.
- **setuptools** (PEP 517/518 build backend) configured through `pyproject.toml`, with a `src` package layout.
- **pytest** as the test framework (development dependency only).

No machine learning, NLP, or data science libraries are installed or required at this stage.

## Project Structure

```text
FUCK/
├── src/
│   └── fuckkit/
│       ├── __init__.py        # Public package API and version
│       ├── cli.py             # Placeholder CLI entry point (future sprint)
│       ├── models.py          # FailureRecord dataclass
│       ├── preprocessing.py   # Normalization, tokenization, keywords, result
│       └── validation.py      # validate_description and exceptions
├── tests/
│   ├── test_models.py         # FailureRecord tests
│   ├── test_preprocessing.py  # Preprocessing tests
│   └── test_validation.py     # Input validation tests
├── examples/                  # Reserved for usage examples
├── .gitignore
├── pyproject.toml
├── README.md
└── requirements.txt
```

## Installation

### Prerequisites

- Python 3.11 or newer.

### Recommended: virtual environment

Create and activate a virtual environment from the repository root:

```bash
python -m venv .venv
```

```bash
# Windows (PowerShell)
.venv\Scripts\Activate.ps1

# macOS / Linux
source .venv/bin/activate
```

Install the package in editable mode with development dependencies:

```bash
python -m pip install -e ".[dev]"
```

Alternatively, install from `requirements.txt` (editable install plus pytest):

```bash
python -m pip install -r requirements.txt
```

For runtime use only, without test dependencies:

```bash
python -m pip install -e .
```

## Running the Tests

Run the test suite from the repository root:

```bash
python -m pytest
```

The suite covers input validation (`tests/test_validation.py`), the data model (`tests/test_models.py`), and preprocessing (`tests/test_preprocessing.py`).

## Usage

### Validating a Failure Description

```python
from fuckkit import validate_description

raw = "  Pump P-17 overheated (92 °C).\n"
text = validate_description(raw)
print(repr(text))  # 'Pump P-17 overheated (92 °C).'
```

Validation trims surrounding whitespace and preserves case, punctuation, internal whitespace, line breaks, and Unicode content.

Invalid input raises a clear exception:

```python
from fuckkit import (
    DescriptionTooLongError,
    EmptyDescriptionError,
    NonAlphanumericDescriptionError,
    validate_description,
)

try:
    validate_description("   \n\t")
except EmptyDescriptionError as exc:
    print(exc)  # description must not contain only whitespace

try:
    validate_description("a" * 10_001)
except DescriptionTooLongError as exc:
    print(exc)  # description must not exceed 10,000 characters after trimming (got 10,001)

try:
    validate_description("!!! --- ???")
except NonAlphanumericDescriptionError as exc:
    print(exc)  # description must contain at least one alphanumeric character

try:
    validate_description(123)  # type: ignore[arg-type]
except TypeError as exc:
    print(exc)  # description must be a str, got int
```

### Creating a Failure Record

`FailureRecord.from_description` validates the input and keeps both the exact original text and the validated text:

```python
from fuckkit import FailureRecord

raw = "  Database connection refused after 3 retries.\n"
record = FailureRecord.from_description(raw)

print(repr(record.original_description))
# '  Database connection refused after 3 retries.\n'

print(repr(record.validated_description))
# 'Database connection refused after 3 retries.'
```

`FailureRecord` is an immutable (frozen) dataclass with two fields: `original_description` and `validated_description`. It remains focused on preserving input text; preprocessing output is represented separately by the immutable `PreprocessingResult` returned from `preprocess()`.

### Preprocessing a Failure Description

`preprocess()` accepts either a description string or a `FailureRecord` and returns an immutable `PreprocessingResult`:

```python
from fuckkit import FailureRecord, preprocess

raw = "  The HTTP server   returned 404 on 10.0.0.1;\tretry=3.\n"
result = preprocess(raw)

result.original_description
# '  The HTTP server   returned 404 on 10.0.0.1;\tretry=3.\n'
result.validated_description
# 'The HTTP server   returned 404 on 10.0.0.1;\tretry=3.'
result.normalized_description
# 'The HTTP server returned 404 on 10.0.0.1; retry=3.'
result.tokens
# ('The', 'HTTP', 'server', 'returned', '404', 'on', '10.0.0.1', 'retry=3')
result.keywords
# ('HTTP', 'server', 'returned', '404', '10.0.0.1', 'retry=3')

record = FailureRecord.from_description(raw)
preprocess(record) == result  # True; preprocess also accepts a FailureRecord
```

### Preprocessing Helpers and Custom Stopwords

The underlying steps are available as small, deterministic functions:

```python
from fuckkit import extract_keywords, normalize_description, tokenize

normalize_description("  Disk\tfailure\n")
# 'Disk failure'

tokens = tokenize("ERR_CONNECTION_RESET on 10.0.0.1 (timeout=5000ms)")
# ('ERR_CONNECTION_RESET', 'on', '10.0.0.1', 'timeout=5000ms')

extract_keywords(tokens)
# ('ERR_CONNECTION_RESET', '10.0.0.1', 'timeout=5000ms')

extract_keywords(tokens, stopwords={"on", "10.0.0.1"})
# ('ERR_CONNECTION_RESET', 'timeout=5000ms')
```

Custom `stopwords` replace `DEFAULT_STOPWORDS`; pass an empty collection to disable stopword filtering. Invalid inputs raise `TypeError` or the corresponding validation exception.

## Preprocessing

Preprocessing is implemented in `fuckkit.preprocessing` using only the Python standard library. It turns failure descriptions into deterministic structured representations for future rule-based and machine-learning stages. It does not classify failures, detect anomalies, or produce diagnoses.

### Validation vs. Preprocessing

| Aspect | Validation | Preprocessing |
| --- | --- | --- |
| Entry points | `validate_description()` | `preprocess()`, `normalize_description()`, `tokenize()`, `extract_keywords()` |
| Purpose | Decide whether input is acceptable and trim surrounding whitespace. | Derive normalized text, tokens, and keywords for analysis. |
| Output | A validated `str`. | An immutable `PreprocessingResult` (or `str` / `tuple[str, ...]` from helper functions). |
| Whitespace | Trims leading and trailing whitespace only; internal whitespace and line breaks are preserved exactly. | The normalized form collapses every whitespace run (spaces, tabs, newlines, Unicode whitespace) into one space. Original and validated text remain available unchanged. |
| Case, punctuation, identifiers | Preserved exactly. | Preserved in normalized text. Tokens keep case, numbers, and internal technical connectors; surrounding punctuation is dropped from tokens. |
| Failure handling | Raises `TypeError` or `DescriptionValidationError` subclasses. | Re-applies validation and raises the same exceptions; invalid `preprocess()` source types raise `TypeError`. |

Preprocessing never replaces the original description. `original_description` remains verbatim, `validated_description` is preserved alongside it, and only `normalized_description`, `tokens`, and `keywords` are derived.

### What Preprocessing Does

1. **Normalization** (`normalize_description(description)`): validates the description (so invalid input raises the same errors as Sprint 2), removes leading and trailing whitespace, and collapses every internal run of whitespace into a single space. It never lowercases text and never removes punctuation, numbers, identifiers, or technical symbols. It is deterministic and idempotent.
2. **Tokenization** (`tokenize(description)`): validates and normalizes the description, then extracts tokens with a lightweight regular-expression tokenizer. Tokens preserve letter case and numeric information, and keep common technical connectors inside a token: underscores, dots, hyphens, slashes, colons, at signs, plus signs, equals signs, and bracketed alphanumeric segments such as `[08006]`. A leading slash is kept for paths such as `/dev/sda`. Separating punctuation around tokens is discarded. This is a lexical helper, not a programming-language parser.
3. **Keyword extraction** (`extract_keywords(tokens, stopwords=None)`): processes tokens in order, strips surrounding whitespace, skips tokens without alphanumeric characters, removes stopwords case-insensitively, and removes duplicates case-insensitively so the first spelling wins. Numbers, identifiers, and technical terms are kept unless explicitly listed as stopwords.
4. **Structuring** (`preprocess(source, stopwords=None)`): validates the input, runs normalization, tokenization, and keyword extraction, and returns an immutable `PreprocessingResult`. `source` may be a description string (raw or already validated) or a `FailureRecord`; for a record, the original description is preserved verbatim and the record's validated description is re-validated.

### Tokenization Examples

| Input | Tokens |
| --- | --- |
| `HTTP 404` | `('HTTP', '404')` |
| `ERR_CONNECTION_RESET` | `('ERR_CONNECTION_RESET',)` |
| `SQLSTATE[08006]` | `('SQLSTATE[08006]',)` |
| `NullPointerException` | `('NullPointerException',)` |
| `v2.0` | `('v2.0',)` |
| `10.0.0.1` | `('10.0.0.1',)` |
| `timeout=5000ms` | `('timeout=5000ms',)` |
| `connection refused` | `('connection', 'refused')` |

### Stopwords

`DEFAULT_STOPWORDS` is a `frozenset` of common English function words: articles and determiners, basic prepositions, coordinating conjunctions, forms of *be*, *have*, and *do*, pronouns, and a few common adverbs. It deliberately excludes domain terms such as `error`, `failure`, and `timeout`, negations such as `not` and `no`, and temporal or relational words such as `after`; filtering is kept conservative.

Pass `stopwords=...` to `extract_keywords()` or `preprocess()` to replace the default set with your own iterable of words. Matching is case-insensitive. Passing an empty collection disables stopword filtering. Stopwords are matched against whole tokens, not substrings: filtering `in` does not remove `index`, and filtering `timeout` does not remove `timeout=5000ms`.

### Result and Retained Information

`PreprocessingResult` is a frozen, slotted dataclass whose sequence fields are tuples; preprocessing never mutates the caller's input or the result.

| Field | Type | Content retained |
| --- | --- | --- |
| `original_description` | `str` | The exact text supplied by the caller, including surrounding whitespace. |
| `validated_description` | `str` | The description after validation, with surrounding whitespace trimmed. |
| `normalized_description` | `str` | The validated description with all whitespace runs collapsed to single spaces. Case, punctuation, numbers, identifiers, and technical symbols are preserved. |
| `tokens` | `tuple[str, ...]` | Tokens in order of appearance, preserving case, numbers, identifiers, error codes, IP-address and version-like strings, and technical connectors. |
| `keywords` | `tuple[str, ...]` | Deduplicated tokens in first-occurrence order after stopword filtering. |

## Input Constraints

`validate_description(description: str) -> str` applies the following rules:

| Aspect | Behavior |
| --- | --- |
| Accepted input type | `str` only. Any non-string value raises `TypeError`. |
| Maximum character length | 10,000 characters (`MAX_DESCRIPTION_LENGTH`), measured after surrounding whitespace is trimmed. |
| Empty input | `""` raises `EmptyDescriptionError` with the message `description must not be empty`. |
| Whitespace-only input | Raises `EmptyDescriptionError` with the message `description must not contain only whitespace`. |
| Missing alphanumeric content | Punctuation-only or symbol-only text raises `NonAlphanumericDescriptionError`. Unicode letters and digits count as alphanumeric. |
| Input exceeding maximum length | Raises `DescriptionTooLongError`. |
| Normalization | Leading and trailing whitespace is trimmed. Nothing else is changed: case, punctuation, internal whitespace, and line breaks are preserved. |
| Expected output | A `str`: the validated, trimmed description. |
| Original text | The caller's string is never mutated. `FailureRecord` preserves the raw `original_description` alongside `validated_description`. |

Validation checks run in this order: type, trimming, empty/whitespace-only, maximum length, alphanumeric content.

Preprocessing entry points that accept a description (`normalize_description`, `tokenize`, and `preprocess` with a string) re-apply validation, so the same constraints and exceptions apply. `preprocess()` with a `FailureRecord` re-validates the record's `validated_description`.

### Exception Hierarchy

```text
TypeError                                # non-string input
ValueError
└── DescriptionValidationError
    ├── EmptyDescriptionError            # empty or whitespace-only input
    ├── DescriptionTooLongError          # trimmed length exceeds 10,000
    └── NonAlphanumericDescriptionError  # no alphanumeric characters
```

All content validation errors inherit from `DescriptionValidationError`, which is a `ValueError`, so callers can catch either the specific error or the general category.

## Current Limitations

- Inputs are plain-text failure descriptions only. File uploads, API endpoints, databases, persistence, and external integrations do not exist.
- Only validation, the `FailureRecord` model, and deterministic preprocessing are implemented.
- Preprocessing is lexical and deterministic, not statistical: there is no stemming, lemmatization, spell correction, part-of-speech tagging, named-entity recognition, embeddings, or language model.
- The tokenizer is regular-expression based and is not a programming-language parser. Punctuation outside the connector set separates tokens, so complex URLs, Windows-style paths, and contractions such as `doesn't` may split; writing systems without word separators (for example Chinese or Japanese) remain one token per uninterrupted run. Separating punctuation is dropped from tokens but retained in `normalized_description`.
- `DEFAULT_STOPWORDS` covers common English function words only; pass custom stopwords for other languages or domains. Keyword deduplication is case-insensitive and keeps the first spelling.
- No classification, anomaly detection, root-cause analysis, rule engine, machine learning, or explanation features are implemented.
- The `fuck` CLI entry point exists but only prints a placeholder notice; `cli.py` is otherwise a placeholder.
- `FailureRecord.from_description` is the validated entry point. Direct dataclass construction stores the supplied fields without re-validating them; `preprocess(record)` re-validates the record's `validated_description` before use.

## Planned Development Roadmap

| Part | Sprint | Scope | Status |
| --- | --- | --- | --- |
| Part I | Sprint 1 | Project foundation, packaging, test framework | Complete |
| Part I | Sprint 2 | `FailureRecord` data model and input validation | Complete |
| Part I | Sprint 3 | Preprocessing and structuring | Complete |
| Later parts | TBD | Rule-based analysis, classification, anomaly detection, ML analysis, evidence-based explanations, CLI features | Planned — not started |

The roadmap is indicative. Later sprints are defined and authorized separately; nothing beyond Part I, Sprint 3 is implemented in this codebase.
