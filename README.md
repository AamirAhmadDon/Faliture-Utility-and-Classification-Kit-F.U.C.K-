# FUCK™ — Failure Understanding & Classification Kit

**FUCK™** (full name: **Failure Understanding & Classification Kit**) is a general-purpose, modular failure analysis toolkit.

Its long-term objective is to accept failure information from different domains — software, infrastructure, industrial systems, networks, databases, and other systems — understand the supplied information, classify failures, identify anomalies, and eventually provide evidence-based explanations.

> **Development status:** Part I, Sprints 1–6 are implemented: the package foundation, the `FailureRecord` data model and input validation, deterministic preprocessing (normalization, tokenization, keyword extraction, and `PreprocessingResult`), the deterministic rule engine foundation (`ClassificationRule`, `RuleEngine`, `RuleMatch`, and `ClassificationResult`), an initial bounded default failure taxonomy and rule library (`FailureCategory` and `DEFAULT_RULES`), and deterministic rule-match evidence (`observed_tokens`, supporting `matched_tokens`, `other_matches`, and `selection_reason`). The default library is a small lexical starting point, not a comprehensive failure classification system. Rule matches and selection reasons are lexical evidence only and do not establish root causes or confidence; anomaly detection, machine learning, confidence scoring, root-cause analysis, and broader diagnostic explanations are **not** implemented yet.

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
- [Initial Default Failure Taxonomy and Rule Library](#initial-default-failure-taxonomy-and-rule-library)
- [Input Constraints](#input-constraints)
- [Current Limitations](#current-limitations)
- [Planned Development Roadmap](#planned-development-roadmap)

## Project Overview

FUCK™ is designed around a **hybrid** analysis approach:

- **Rule-based analysis** for deterministic, explainable checks.
- **Machine learning-based analysis** for pattern recognition where rules are insufficient.
- **Evidence-based explanations** that connect outcomes back to the supplied failure information.

The current scope is deliberately limited to Part I, Sprints 1–6. The toolkit can validate raw failure descriptions, preserve the original and validated text in an immutable `FailureRecord`, transform descriptions into deterministic normalized text, tokens, and keywords via an immutable `PreprocessingResult`, define explicit classification rules, evaluate them with `RuleEngine`, use a bounded initial `FailureCategory`/`DEFAULT_RULES` library, and report deterministic rule-match evidence through immutable `ClassificationResult` values. Rule matches, supporting tokens, observed tokens, and precedence reasons are lexical evidence only; no confidence score, causal claim, or root-cause diagnosis is produced. No comprehensive rule system, anomaly detection, machine learning, root-cause analysis, or broader diagnostic explanation features are implemented yet.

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
| Initial failure taxonomy and default rule library | Part I — Sprint 5 | Implemented |
| Rule-match evidence and ambiguity reporting | Part I — Sprint 6 | Implemented |
| Anomaly detection, ML analysis, root-cause analysis, broader explanations | Later parts | Not started |

Current version: **0.1.0** (pre-alpha).

## Architecture Direction

Responsibilities are separated by module so that later sprints can extend the toolkit without concentrating logic in one place:

| Module | Responsibility |
| --- | --- |
| `fuckkit.models` | Structured data representation (`FailureRecord`, `ClassificationStatus`, `RuleMatch`, `ClassificationResult` with observed-token evidence and precedence explanation). |
| `fuckkit.validation` | Input validation and validation exceptions. |
| `fuckkit.preprocessing` | Deterministic normalization, tokenization, keyword extraction, and `PreprocessingResult`. |
| `fuckkit.rules` | Immutable `ClassificationRule` definitions and deterministic `RuleEngine` evaluation. |
| `fuckkit.default_rules` | Bounded initial `FailureCategory` taxonomy and immutable `DEFAULT_RULES` collection. |
| `fuckkit.cli` | Reserved for future CLI functionality; only a placeholder `main` entry point exists. |

Dependencies flow in one direction: `validation` has no internal dependencies, `models` uses `validation`, `preprocessing` uses both `models` and `validation`, `rules` uses `models` and `preprocessing`, and `default_rules` uses `rules` (and the standard library only otherwise). Public names are re-exported through `__init__.py`. Neither lower layer imports a higher one, so there are no circular imports. Preprocessing integrates with `FailureRecord` via `preprocess(record)`, and the rule engine consumes `PreprocessingResult` and returns `ClassificationResult`, giving a one-way data flow: `FailureRecord → preprocess() → PreprocessingResult → RuleEngine.evaluate() → ClassificationResult`. `RuleEngine.evaluate()` also records the actual observed tokens and keywords on the result as auxiliary evidence. The existing `FailureRecord` and `PreprocessingResult` fields, validation behavior, and preprocessing behavior remain unchanged.

The `fuck` console script entry point is registered in `pyproject.toml` and points to `fuckkit.cli:main`. It currently prints a notice that the CLI is not implemented yet.

## Technology Choices

- **Python 3.11+** as the minimum supported Python version.
- **Standard library only** for runtime; there are no third-party runtime dependencies.
- **dataclasses** for immutable, slotted models: `FailureRecord`, `PreprocessingResult`, `ClassificationRule`, `RuleMatch`, `ClassificationResult`, and the frozen `RuleEngine`. Precedence explanations are deterministic computed properties, not stored confidence scores.
- **Regular expressions** (`re` from the standard library) for lightweight tokenization. Rule matching uses exact whole-token membership, not regular expressions.
- **Explicit data rules** (`ClassificationRule`): plain immutable values with deterministic membership checks. No `eval()`, arbitrary expressions, callbacks, or dynamic code execution are involved.
- **`StrEnum` taxonomy** (`FailureCategory`): a small stable vocabulary of lowercase category identifiers. Custom rules remain free to use their own category strings because `ClassificationRule.category` is intentionally free-form.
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
│       ├── default_rules.py   # Initial FailureCategory taxonomy and DEFAULT_RULES
│       ├── models.py          # FailureRecord and classification result models
│       ├── preprocessing.py   # Normalization, tokenization, keywords, result
│       ├── rules.py           # ClassificationRule and deterministic RuleEngine
│       └── validation.py      # validate_description and exceptions
├── tests/
│   ├── test_default_rules.py  # Taxonomy and default rule library tests
│   ├── test_evidence.py       # Classification evidence and ambiguity tests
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

The suite covers input validation (`tests/test_validation.py`), the data models (`tests/test_models.py`), preprocessing (`tests/test_preprocessing.py`), the rule engine and classification results (`tests/test_rules.py`), the initial taxonomy and default rule library (`tests/test_default_rules.py`), and rule-match evidence and ambiguity reporting (`tests/test_evidence.py`).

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
result.observed_tokens
# ('Database', 'connection', 'refused', 'after', '3', 'retries')
result.selection_reason
# "Selected 'demo-db-connection-refused': only matching rule."
```

When no rule matches, the result is explicitly unmatched and no category is invented; only actual observed tokens are retained as available evidence:

```python
unmatched = engine.evaluate(preprocess("Disk usage at 95% on /dev/sda."))

unmatched.status is ClassificationStatus.UNMATCHED  # True
unmatched.category                                  # None
unmatched.matched_rule_id                           # None
unmatched.matches                                   # ()
unmatched.selected_match                            # None
unmatched.observed_tokens
# ('Disk', 'usage', 'at', '95', 'on', '/dev/sda')
unmatched.selection_reason                          # 'No rule matched.'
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

Rule-based classification is implemented in `fuckkit.rules` and `fuckkit.models`. It provides the deterministic, explainable side of FUCK™'s hybrid analysis direction: callers define explicit rules as plain immutable data, and the engine evaluates them against a `PreprocessingResult`. Sprint 4 provides the rule representation, engine, and immutable result models. Sprint 5 adds the bounded initial taxonomy and default rule library in `fuckkit.default_rules`; it is a starting point for common lexical cues, not a comprehensive failure classification system. Sprint 6 adds actual observed-token evidence and deterministic precedence explanations to `ClassificationResult`, without adding confidence scores or causal claims. Rules in the example above are explicitly **demonstration rules**. See [Initial Default Failure Taxonomy and Rule Library](#initial-default-failure-taxonomy-and-rule-library) for the built-in library.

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
| `observed_tokens` | `tuple[str, ...]` | Actual unique token and keyword spellings considered during evaluation, in first-appearance order, preserving first observed spelling. Engine-produced results include this evidence for matched and unmatched outcomes; direct construction defaults it to `()`. Excluded from equality comparisons for backward compatibility. |
| `selection_reason` | `str` | Property giving a deterministic explanation of rule precedence (or `"No rule matched."` when unmatched). It describes ordering policy only and is not a confidence score or root-cause diagnosis. |

Each `RuleMatch` is also an immutable, slotted dataclass exposing `rule_id`, `category`, `description`, `priority`, and `matched_tokens`. For a matching rule, `matched_tokens` is the supporting evidence: the actual observed token or keyword spellings that satisfied that rule's required terms. It contains no rule-authored placeholder text and no excluded tokens. `ClassificationResult` enforces its consistency invariants: an unmatched result cannot carry a category, matched rule ID, or matches; a matched result must contain at least one match whose category and rule ID agree with the result's `category` and `matched_rule_id`; `observed_tokens` must be a tuple of strings. The trailing `observed_tokens` field defaults to `()` and is excluded from equality comparisons so results built with the original five constructor fields retain their existing equality behavior.

### Evidence and Ambiguity Resolution

Every result reports only evidence that was actually evaluated:

- **Matching rule and category:** `matched_rule_id` and `category` identify the selected rule, while `selected_match` exposes its `rule_id`, `category`, `description`, and `priority`.
- **Supporting required tokens:** `selected_match.matched_tokens` lists the actual observed token/keyword spellings satisfying that rule's required terms, in first-appearance order. Each entry in `other_matches` similarly carries its own `matched_tokens`.
- **Other matching rules:** `matches` retains every matching rule in precedence order; `other_matches` contains all matches after the selected one.
- **Precedence reason:** `selection_reason` deterministically states whether the selected rule was the only match, won on higher priority, or won an equal-priority tie by ascending `rule_id`.
- **Available unmatched evidence:** Engine-produced matched and unmatched results both expose `observed_tokens`, the unique token/keyword spellings actually examined. An unmatched result has no matches invented and reports `selection_reason` as `"No rule matched."`.

`selection_reason` formats are deterministic:

- Unmatched: `"No rule matched."`
- Single match: `"Selected '<rule_id>': only matching rule."`
- Higher priority: `"Selected '<rule_id>': higher priority than N other matching rule(s) (P > nextP)."`
- Equal-priority tie: `"Selected '<rule_id>': highest priority (P) tied with N other matching rule(s); smaller rule_id sorts first ('<rule_id>' < '<next_rule_id>')."`
- For a manually constructed result whose stored matches are not in precedence order, the property falls back to identifying the first entry in `matches` rather than asserting a false priority comparison.

Ambiguity is resolved deterministically from stored rule definitions and observed tokens:

| Situation | Deterministic behavior | Reported evidence |
| --- | --- | --- |
| Multiple matches with different priorities | Highest `priority` is selected; all matches remain sorted by descending priority. | Selected match, ordered `other_matches`, priorities, and the higher-priority `selection_reason`. |
| Multiple matches with equal priority | Ascending `rule_id` using standard Python string ordering selects the first; all tied matches remain present. | `selection_reason` names the tie and compares the selected `rule_id` with the next tied `rule_id`. |
| Related categories or same-category rules | Precedence does not merge categories or suppress alternatives; each `RuleMatch` keeps its own category and priority. | Selected category plus each match's category in `matches` and `other_matches`. |
| Required and excluded tokens both present | The rule does not match and is omitted from `matches` and `other_matches`; a lower-precedence eligible rule may be selected instead. | `observed_tokens` still shows the actual tokens present; the excluded rule is absent from match evidence. |
| No rule matches | The result is explicitly unmatched with no category, rule ID, confidence, or fabricated match. | `observed_tokens` and `"No rule matched."`; `matches` is `()`. |

A high priority is a deterministic ordering policy, not evidence of greater probability, severity, or causal importance. Different rules and categories may match the same description; lexical token matches only support that the supplied text contains the matched terms. They do not prove an underlying root cause.

### Unmatched Behavior

When the rule collection is empty or no rule matches, evaluation returns an explicit unmatched result: `status` is `ClassificationStatus.UNMATCHED`, `category` and `matched_rule_id` are `None`, `matches` is `()`, `selected_match` is `None`, and `other_matches` is `()`. `selection_reason` is `"No rule matched."` and engine-produced results still expose the actual `observed_tokens` considered; direct construction defaults `observed_tokens` to `()`. No fallback category is invented, and ordinary non-matches do not raise an exception. `original_description` is still preserved verbatim. Invalid engine inputs raise `TypeError` instead. Near-miss or excluded-rule diagnostics are not included.

`ClassificationStatus` is a string enum with the values `"matched"` and `"unmatched"`. Rule-based results contain no confidence score, no machine-learning fields, and no root-cause diagnosis; those capabilities are outside Sprints 4–6.

## Initial Default Failure Taxonomy and Rule Library

`fuckkit.default_rules` provides the initial built-in vocabulary and a bounded, inspectable starting collection for common software and infrastructure failures. The public package exports `FailureCategory` and `DEFAULT_RULES`. This library is intentionally an **initial bounded collection**: it is not exhaustive, not a complete failure ontology, and not a root-cause detector.

### Failure Categories

`FailureCategory` is a `StrEnum` of eight stable lowercase identifiers:

| Category value | Illustrative lexical cues |
| --- | --- |
| `network_connectivity` | `connection refused`, `connection reset`, `network unreachable` |
| `timeout` | `timeout`, `timed out`, `deadline exceeded` |
| `authentication_authorization` | `access denied`, `authentication failed`, `invalid credentials`, `login failed` |
| `database_connectivity` | `database connection failed`, `database connection refused`, `database unreachable` |
| `resource_exhaustion` | `disk full`, `no space`, `OOM`, `out of memory` |
| `application_runtime` | `traceback`, `NullPointerException`, `unhandled exception`, unmatched `exception` |
| `configuration` | `configuration error`, `configuration invalid`, `configuration missing`, `configuration validation failed` |
| `input_data_validation` | `field required`, `invalid input`, `missing field`, `validation error`, `validation failed` |

These examples illustrate the lexicon; matching still uses whole-token, case-insensitive membership only. For example, `timeout=5000ms` is one token and does not match the term `timeout`, and `errors` does not match `error`.

### Default Rule Collection

`DEFAULT_RULES` is an immutable tuple of 30 `ClassificationRule` instances covering all eight categories. Each rule has a unique `rule_id`, a category value from `FailureCategory`, a description, explicit required tokens, deliberate optional exclusions, and a priority from a consistent specificity band:

| Required-token count | Priority band |
| --- | --- |
| 1 | `40` |
| 2 | `60` |
| 3 or more | `80` |

Rules use only plain immutable data and exact token membership; there are no expressions, callbacks, dynamic execution, or hidden state. `DEFAULT_RULES` can be inspected directly (for example, `DEFAULT_RULES[0].required_tokens` or `rule.description`). Two deliberate exclusion patterns keep cues scoped:

- `runtime-exception` requires `exception` but excludes `handled` and `expected`; `runtime-unhandled-exception` has higher priority and requires both `unhandled` and `exception`.
- The five `input_*` rules exclude `configuration` and `config`, so configuration-related descriptions are not misclassified as input validation; configuration rules classify those cues instead.

Priority and tie resolution are the same as the engine semantics above: higher priority wins; equal priority is resolved by ascending `rule_id`. `RuleEngine()` still defaults to an empty rule collection for backward compatibility. Use `RuleEngine(DEFAULT_RULES)` explicitly (or combine `DEFAULT_RULES` with custom rules).

### Using the Default Rules

```python
from fuckkit import (
    DEFAULT_RULES,
    ClassificationStatus,
    RuleEngine,
    preprocess,
)

engine = RuleEngine(DEFAULT_RULES)
result = engine.evaluate(preprocess("Database connection refused"))

result.status is ClassificationStatus.MATCHED  # True
result.category                                 # 'database_connectivity'
result.matched_rule_id                          # 'database-connection-refused'
result.selected_match.matched_tokens
# ('Database', 'connection', 'refused')
[match.rule_id for match in result.matches]
# ['database-connection-refused', 'network-connection-refused']
result.observed_tokens
# ('Database', 'connection', 'refused')
result.selection_reason
# "Selected 'database-connection-refused': higher priority than 1 "
# "other matching rule (80 > 60)."
```

The database rule wins because its priority is `80`, higher than the network rule's `60`. Both matches remain inspectable in `matches`; `selected_match` is the first and `other_matches` contains the rest. For each match, `matched_tokens` contains only the observed spellings satisfying that rule's required terms, while `observed_tokens` contains all actual observed token/keyword spellings considered.

Equal priorities are resolved deterministically without treating the choice as a root cause:

```python
tie = engine.evaluate(preprocess("Login authentication failed"))

tie.matched_rule_id  # 'auth-authentication-failed'
[match.rule_id for match in tie.matches]
# ['auth-authentication-failed', 'auth-login-failed']
[match.priority for match in tie.matches]  # [60, 60]
tie.observed_tokens
# ('Login', 'authentication', 'failed')
tie.selection_reason
# "Selected 'auth-authentication-failed': highest priority (60) tied "
# "with 1 other matching rule; smaller rule_id sorts first "
# "('auth-authentication-failed' < 'auth-login-failed')."
```

Unmatched descriptions return an explicit unmatched result rather than inventing a category:

```python
unmatched = engine.evaluate(preprocess("Host unreachable"))
unmatched.status is ClassificationStatus.UNMATCHED  # True
unmatched.category                                  # None
unmatched.matched_rule_id                           # None
unmatched.matches                                   # ()
unmatched.observed_tokens                           # ('Host', 'unreachable')
unmatched.selection_reason                          # 'No rule matched.'

excluded = engine.evaluate(preprocess("Exception handled successfully"))
excluded.status is ClassificationStatus.UNMATCHED  # True
excluded.observed_tokens
# ('Exception', 'handled', 'successfully')
excluded.selection_reason                           # 'No rule matched.'
```

Here `Host unreachable` is a deliberate gap in this bounded library, and `Exception handled successfully` is unmatched because the `runtime-exception` rule excludes `handled`.

### Extending or Overriding the Default Rules

Custom rules are still ordinary `ClassificationRule` values. Combine them with `DEFAULT_RULES` to extend coverage or override precedence; a custom priority higher than a default rule's priority wins, and duplicate `rule_id` values are rejected by `RuleEngine`:

```python
from fuckkit import (
    DEFAULT_RULES,
    ClassificationRule,
    FailureCategory,
    RuleEngine,
    preprocess,
)

custom = ClassificationRule(
    rule_id="custom-host-unreachable",
    category=FailureCategory.NETWORK_CONNECTIVITY.value,
    description="Custom demonstration: host was reported as unreachable.",
    required_tokens=("host", "unreachable"),
    priority=60,
)
engine = RuleEngine((*DEFAULT_RULES, custom))
result = engine.evaluate(preprocess("Host unreachable"))

result.matched_rule_id  # 'custom-host-unreachable'
result.category         # 'network_connectivity'
```

Custom categories remain free-form strings; only the built-in `DEFAULT_RULES` use `FailureCategory` values.

### Purpose and Limits

The initial library provides a deterministic, explainable baseline for recognisable software and infrastructure failure wording. It distinguishes its scope from a future comprehensive rule system: it has only 30 lexical rules, no morphological or multilingual expansion, no negation parsing beyond explicit exclusions, no semantic inference, no confidence scores, and no domain-specific coverage beyond the cues listed above. A lexical match is evidence that the description contains the required terms; it does not prove the underlying root cause.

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
- Only validation, the `FailureRecord` model, deterministic preprocessing, the rule engine foundation, the bounded initial taxonomy/default rules, and rule-match evidence are implemented. The default library is intentionally small and is not a comprehensive rule system or root-cause catalogue.
- Preprocessing is lexical and deterministic, not statistical: there is no stemming, lemmatization, spell correction, part-of-speech tagging, named-entity recognition, embeddings, or language model.
- The tokenizer is regular-expression based and is not a programming-language parser. Punctuation outside the connector set separates tokens, so complex URLs, Windows-style paths, and contractions such as `doesn't` may split; writing systems without word separators (for example Chinese or Japanese) remain one token per uninterrupted run. Separating punctuation is dropped from tokens but retained in `normalized_description`.
- `DEFAULT_STOPWORDS` covers common English function words only; pass custom stopwords for other languages or domains. Keyword deduplication is case-insensitive and keeps the first spelling.
- Classification uses caller-supplied or default explicit rules with exact whole-token, case-insensitive matching. There are no wildcards, regular expressions, stemming, negation parsing, or natural-language inference. The highest-precedence matching rule is selected for `category` and `matched_rule_id`, while all matching rules remain available in `matches`.
- Custom rule category names are free-form strings and are not validated against `FailureCategory` (only the built-in `DEFAULT_RULES` use taxonomy values); rule IDs are only checked for uniqueness within a `RuleEngine`. Rules are manually authored and immutable. The built-in taxonomy is deliberately bounded to eight categories and 30 rules and does not cover many failure domains or phrasings.
- Rule-match evidence is limited to actual observed tokens, supporting `matched_tokens`, ordered matches, and deterministic `selection_reason` text. A match or high priority does not establish probability, severity, or root cause, and different categories may share lexical cues. Unmatched results include actual `observed_tokens` but do not report near-miss rules or which rules were blocked by exclusions. For manually constructed results whose stored matches are not ordered by engine precedence, `selection_reason` identifies only the first stored entry.
- No confidence scoring, anomaly detection, root-cause analysis, machine-learning analysis, or broader diagnostic explanation features are implemented. Rule-precedence explanations are not causal diagnoses.
- The `fuck` CLI entry point exists but only prints a placeholder notice; `cli.py` is otherwise a placeholder.
- `FailureRecord.from_description` is the validated entry point. Direct dataclass construction stores the supplied fields without re-validating them; `preprocess(record)` re-validates the record's `validated_description` before use.

## Planned Development Roadmap

| Part | Sprint | Scope | Status |
| --- | --- | --- | --- |
| Part I | Sprint 1 | Project foundation, packaging, test framework | Complete |
| Part I | Sprint 2 | `FailureRecord` data model and input validation | Complete |
| Part I | Sprint 3 | Preprocessing and structuring | Complete |
| Part I | Sprint 4 | Rule engine foundation and classification results | Complete |
| Part I | Sprint 5 | Initial failure taxonomy and default rule library | Complete |
| Part I | Sprint 6 | Rule-match evidence and ambiguity reporting | Complete |
| Later parts | TBD | Comprehensive rule-library expansion, anomaly detection, ML analysis, root-cause analysis, broader diagnostic explanations, CLI features | Planned — not started |

The roadmap is indicative. Later sprints are defined and authorized separately; nothing beyond Part I, Sprint 6 is implemented in this codebase.
