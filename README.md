# FUCK™ — Failure Understanding & Classification Kit

**FUCK™** (full name: **Failure Understanding & Classification Kit**) is a general-purpose, modular failure analysis toolkit.

Its long-term objective is to accept failure information from different domains — software, infrastructure, industrial systems, networks, databases, and other systems — understand the supplied information, classify failures, identify anomalies, and eventually provide evidence-based explanations.

> **Development status:** Part I, Sprints 1–4 are implemented: the package foundation, the `FailureRecord` data model and input validation, deterministic preprocessing (normalization, tokenization, keyword extraction, and `PreprocessingResult`), and the deterministic rule engine foundation (`ClassificationRule`, `RuleEngine`, `RuleMatch`, and `ClassificationResult`). No built-in comprehensive rule library is shipped; rules shown in this README are explicitly labeled demonstration rules. Anomaly detection, machine learning, root-cause analysis, and explanations are **not** implemented yet.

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
- [Rule-Based Classification](#rule-based-classification)
- [Input Constraints](#input-constraints)
- [Current Limitations](#current-limitations)
- [Planned Development Roadmap](#planned-development-roadmap)

## Project Overview

FUCK™ is designed around a **hybrid** analysis approach:

- **Rule-based analysis** for deterministic, explainable checks.
- **Machine learning-based analysis** for pattern recognition where rules are insufficient.
- **Evidence-based explanations** that connect outcomes back to the supplied failure information.

The current scope is deliberately limited to Part I, Sprints 1–4. The toolkit can validate raw failure descriptions, preserve the original and validated text in an immutable `FailureRecord`, transform descriptions into deterministic normalized text, tokens, and keywords via an immutable `PreprocessingResult`, and evaluate explicit classification rules to produce an immutable `ClassificationResult`. Rule-based classification is a deterministic foundation; no comprehensive built-in rule library, anomaly detection, machine learning, root-cause analysis, or explanations are implemented yet.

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
| Rule-based classification foundation | Part I — Sprint 4 | Implemented |
| Anomaly detection, ML analysis, root-cause analysis, explanations | Later parts | Not started |

Current version: **0.1.0** (pre-alpha).

## Architecture Direction

Responsibilities are separated by module so that later sprints can extend the toolkit without concentrating logic in one place:

| Module | Responsibility |
| --- | --- |
| `fuckkit.models` | Structured data representation (`FailureRecord`, `ClassificationStatus`, `RuleMatch`, `ClassificationResult`). |
| `fuckkit.validation` | Input validation and validation exceptions. |
| `fuckkit.preprocessing` | Deterministic normalization, tokenization, keyword extraction, and `PreprocessingResult`. |
| `fuckkit.rules` | Immutable `ClassificationRule` definitions and deterministic `RuleEngine` evaluation. |
| `fuckkit.cli` | Reserved for future CLI functionality; only a placeholder `main` entry point exists. |

Dependencies flow in one direction: `validation` has no internal dependencies, `models` uses `validation`, `preprocessing` uses both `models` and `validation`, and `rules` uses `models` and `preprocessing`. Neither `models` nor `preprocessing` imports `rules`, so there are no circular imports. Preprocessing integrates with `FailureRecord` via `preprocess(record)`, and the rule engine consumes `PreprocessingResult` and returns `ClassificationResult`, giving a one-way data flow: `FailureRecord → preprocess() → PreprocessingResult → RuleEngine.evaluate() → ClassificationResult`. The existing `FailureRecord` and `PreprocessingResult` fields, validation behavior, and preprocessing behavior remain unchanged.

The `fuck` console script entry point is registered in `pyproject.toml` and points to `fuckkit.cli:main`. It currently prints a notice that the CLI is not implemented yet.

## Technology Choices

- **Python 3.11+** as the minimum supported Python version.
- **Standard library only** for runtime; there are no third-party runtime dependencies.
- **dataclasses** for immutable, slotted models: `FailureRecord`, `PreprocessingResult`, `ClassificationRule`, `RuleMatch`, `ClassificationResult`, and the frozen `RuleEngine`.
- **Regular expressions** (`re` from the standard library) for lightweight tokenization. Rule matching uses exact whole-token membership, not regular expressions.
- **Explicit data rules** (`ClassificationRule`): plain immutable values with deterministic membership checks. No `eval()`, arbitrary expressions, callbacks, or dynamic code execution are involved.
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
│       ├── models.py          # FailureRecord and classification result models
│       ├── preprocessing.py   # Normalization, tokenization, keywords, result
│       ├── rules.py           # ClassificationRule and deterministic RuleEngine
│       └── validation.py      # validate_description and exceptions
├── tests/
│   ├── test_models.py         # FailureRecord tests
│   ├── test_preprocessing.py  # Preprocessing tests
│   ├── test_rules.py          # Rule engine and classification result tests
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

The suite covers input validation (`tests/test_validation.py`), the data models (`tests/test_models.py`), preprocessing (`tests/test_preprocessing.py`), and the rule engine and classification results (`tests/test_rules.py`).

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

### Classifying with Demonstration Rules

`RuleEngine` evaluates immutable `ClassificationRule` definitions against a `PreprocessingResult` and returns an immutable `ClassificationResult`:

```python
from fuckkit import (
    ClassificationRule,
    ClassificationStatus,
    FailureRecord,
    RuleEngine,
    preprocess,
)

# Demonstration rules only. This is a minimal usage example, not a
# built-in or comprehensive failure-classification rule library.
engine = RuleEngine(
    [
        ClassificationRule(
            rule_id="demo-db-connection-refused",
            category="database",
            description="Demonstration: database connection refused.",
            required_tokens=("database", "connection", "refused"),
            excluded_tokens=("timeout",),
            priority=5,
        ),
        ClassificationRule(
            rule_id="demo-timeout",
            category="network",
            description="Demonstration: a timeout was reported.",
            required_tokens=("timeout",),
            priority=3,
        ),
    ]
)

record = FailureRecord.from_description(
    "  Database connection refused after 3 retries.\n"
)
result = engine.evaluate(preprocess(record))

result.status is ClassificationStatus.MATCHED  # True
result.category                                 # 'database'
result.matched_rule_id                          # 'demo-db-connection-refused'
result.selected_match.matched_tokens
# ('Database', 'connection', 'refused')
result.other_matches                            # ()
```

When no rule matches, the result is explicitly unmatched and no category is invented:

```python
unmatched = engine.evaluate(preprocess("Disk usage at 95% on /dev/sda."))

unmatched.status is ClassificationStatus.UNMATCHED  # True
unmatched.category                                  # None
unmatched.matched_rule_id                           # None
unmatched.matches                                   # ()
unmatched.selected_match                            # None
```

## Preprocessing

Preprocessing is implemented in `fuckkit.preprocessing` using only the Python standard library. It turns failure descriptions into deterministic structured representations consumed by the rule engine and future machine-learning stages. It does not classify failures, detect anomalies, or produce diagnoses.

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

## Rule-Based Classification

Rule-based classification is implemented in `fuckkit.rules` and `fuckkit.models`. It provides the deterministic, explainable side of FUCK™'s hybrid analysis direction: callers define explicit rules as plain immutable data, and the engine evaluates them against a `PreprocessingResult`. Sprint 4 provides the rule representation, engine, and immutable result models only; it does **not** ship a comprehensive failure taxonomy or rule library. Rules shown in this README are explicitly labeled **demonstration rules**. See [Classifying with Demonstration Rules](#classifying-with-demonstration-rules) for a minimal example.

### Rule Representation

`ClassificationRule` is a frozen, slotted dataclass with six inspectable fields:

| Field | Type | Meaning |
| --- | --- | --- |
| `rule_id` | `str` | Unique rule identifier. `RuleEngine` rejects duplicate IDs using exact string equality. |
| `category` | `str` | Failure category assigned when the rule matches. |
| `description` | `str` | Human-readable description of what the rule detects. |
| `required_tokens` | `frozenset[str]` | Non-empty set of terms that must all be present. |
| `excluded_tokens` | `frozenset[str]` | Terms of which none may be present; defaults to an empty set. |
| `priority` | `int` | Evaluation precedence; higher values win. Defaults to `0`; booleans are rejected. |

Rule construction validates and normalizes the definition:

- `rule_id`, `category`, and `description` must be non-empty strings; surrounding whitespace is stripped.
- `required_tokens` and `excluded_tokens` accept any iterable of strings except a single string, and are stored as immutable `frozenset` instances. `required_tokens` must contain at least one term.
- Each term has surrounding whitespace stripped, must contain no internal whitespace, and must contain at least one alphanumeric character. Case-insensitive duplicate terms within a collection and case-insensitive overlap between required and excluded terms are rejected.
- Rules are plain data: no expressions are evaluated and no callbacks or dynamic code are executed. `"R-1"` and `"r-1"` are distinct rule IDs; category names are free-form strings.

### Evaluation Semantics

`RuleEngine(rules=())` stores its own immutable tuple of rules and exposes it as `engine.rules`. Duplicate `rule_id` values, non-rule items, and non-iterable rule collections are rejected. `RuleEngine.evaluate(preprocessing_result)` accepts a `PreprocessingResult` whose original description is a string and whose `tokens` and `keywords` are tuples of strings; other inputs raise `TypeError`.

Matching is deterministic, whole-token, and case-insensitive:

1. Terms are compared against the union of `preprocessing_result.tokens` and `preprocessing_result.keywords`. For results produced by `preprocess()`, `keywords` is a filtered, deduplicated subset of `tokens`, so every token is visible to rules, including stopwords.
2. Comparison uses Unicode case folding (`str.casefold()`): `Timeout` matches `timeout`, and `Überhitzung` matches `überhitzung`. Observed token spellings are preserved in match evidence.
3. Matching is exact whole-token membership only. There is no substring matching, stemming, lemmatization, wildcard matching, regular-expression matching, negation parsing, or natural-language inference. For example, a rule term `timeout` does not match the token `timeout=5000ms` or `timeouts`; `disk` does not match `disk-0`; `error` does not match `errors`.
4. A rule matches exactly when every term in `required_tokens` is present and no term in `excluded_tokens` is present.
5. All rules are evaluated independently. Matching rules are ordered by descending `priority`, with ties broken by ascending `rule_id` using standard Python string ordering (for example, `"Rule-1"` < `"rule-10"` < `"rule-2"`). The first match is selected. Results are independent of the order in which rules were supplied to the engine.
6. For each matching rule, `RuleMatch.matched_tokens` contains the observed token/keyword spellings that satisfied its required terms, deduplicated case-insensitively and ordered by first appearance in the observed tokens and keywords (not by the rule's set order). Unrelated tokens are ignored.

Evaluation is a pure deterministic operation over the engine's immutable rules and the supplied `PreprocessingResult`: it does not mutate either input and uses no hidden global state. An empty engine or a set of non-matching rules is a normal case, not an error.

### Classification Results

`RuleEngine.evaluate()` returns an immutable, slotted `ClassificationResult`:

| Field or property | Type | Meaning |
| --- | --- | --- |
| `original_description` | `str` | Original description from the preprocessing result, preserved verbatim. |
| `status` | `ClassificationStatus` | `ClassificationStatus.MATCHED` or `ClassificationStatus.UNMATCHED`. |
| `category` | `str` or `None` | Category of the selected (highest-precedence) matching rule, or `None` when unmatched. |
| `matched_rule_id` | `str` or `None` | Rule ID of the selected matching rule, or `None` when unmatched. |
| `matches` | `tuple[RuleMatch, ...]` | All matching rules in precedence order (selected rule first); empty when unmatched. |
| `selected_match` | `RuleMatch` or `None` | Property for the first entry in `matches`, or `None` when unmatched. |
| `other_matches` | `tuple[RuleMatch, ...]` | Property for all entries in `matches` after the selected one, in precedence order. |

Each `RuleMatch` is also an immutable, slotted dataclass exposing `rule_id`, `category`, `description`, `priority`, and `matched_tokens`. `ClassificationResult` enforces its consistency invariants: an unmatched result cannot carry a category, matched rule ID, or matches; a matched result must contain at least one match whose category and rule ID agree with the result's `category` and `matched_rule_id`.

### Unmatched Behavior

When the rule collection is empty or no rule matches, evaluation returns an explicit unmatched result: `status` is `ClassificationStatus.UNMATCHED`, `category` and `matched_rule_id` are `None`, `matches` is `()`, and `selected_match` is `None`. No fallback category is invented, and ordinary non-matches do not raise an exception. `original_description` is still preserved verbatim. Invalid engine inputs raise `TypeError` instead.

`ClassificationStatus` is a string enum with the values `"matched"` and `"unmatched"`. Rule-based results currently contain no confidence score and no machine-learning or diagnostic fields; those capabilities are outside Sprint 4.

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
- Only validation, the `FailureRecord` model, deterministic preprocessing, and the rule engine foundation are implemented. No comprehensive built-in rule library or failure taxonomy is shipped.
- Preprocessing is lexical and deterministic, not statistical: there is no stemming, lemmatization, spell correction, part-of-speech tagging, named-entity recognition, embeddings, or language model.
- The tokenizer is regular-expression based and is not a programming-language parser. Punctuation outside the connector set separates tokens, so complex URLs, Windows-style paths, and contractions such as `doesn't` may split; writing systems without word separators (for example Chinese or Japanese) remain one token per uninterrupted run. Separating punctuation is dropped from tokens but retained in `normalized_description`.
- `DEFAULT_STOPWORDS` covers common English function words only; pass custom stopwords for other languages or domains. Keyword deduplication is case-insensitive and keeps the first spelling.
- Classification is limited to caller-supplied explicit rules with exact whole-token, case-insensitive matching. There are no wildcards, regular expressions, stemming, negation parsing, or natural-language inference. The highest-precedence matching rule is selected for `category` and `matched_rule_id`, while all matching rules remain available in `matches`.
- Category names are free-form strings and are not validated against a taxonomy; rule IDs are only checked for uniqueness within a `RuleEngine`. Rules are manually authored and immutable.
- No confidence scoring, anomaly detection, root-cause analysis, machine-learning analysis, or evidence-based explanation features are implemented.
- The `fuck` CLI entry point exists but only prints a placeholder notice; `cli.py` is otherwise a placeholder.
- `FailureRecord.from_description` is the validated entry point. Direct dataclass construction stores the supplied fields without re-validating them; `preprocess(record)` re-validates the record's `validated_description` before use.

## Planned Development Roadmap

| Part | Sprint | Scope | Status |
| --- | --- | --- | --- |
| Part I | Sprint 1 | Project foundation, packaging, test framework | Complete |
| Part I | Sprint 2 | `FailureRecord` data model and input validation | Complete |
| Part I | Sprint 3 | Preprocessing and structuring | Complete |
| Part I | Sprint 4 | Rule engine foundation and classification results | Complete |
| Later parts | TBD | Rule-library expansion, anomaly detection, ML analysis, root-cause analysis, evidence-based explanations, CLI features | Planned — not started |

The roadmap is indicative. Later sprints are defined and authorized separately; nothing beyond Part I, Sprint 4 is implemented in this codebase.
