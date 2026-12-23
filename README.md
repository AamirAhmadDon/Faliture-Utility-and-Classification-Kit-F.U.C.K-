# FUCK™ — Failure Understanding & Classification Kit

**FUCK™** (full name: **Failure Understanding & Classification Kit**) is a general-purpose, modular failure analysis toolkit.

Its long-term objective is to accept failure information from different domains — software, infrastructure, industrial systems, networks, databases, and other systems — understand the supplied information, classify failures, identify anomalies, and eventually provide evidence-based explanations.

> **Development status:** Part I, Sprints 1 and 2 are implemented: the package foundation, the `FailureRecord` data model, and input validation. Preprocessing, classification, anomaly detection, machine learning, and explanations are **not** implemented yet.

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
- [Input Constraints](#input-constraints)
- [Current Limitations](#current-limitations)
- [Planned Development Roadmap](#planned-development-roadmap)

## Project Overview

FUCK™ is designed around a **hybrid** analysis approach:

- **Rule-based analysis** for deterministic, explainable checks.
- **Machine learning-based analysis** for pattern recognition where rules are insufficient.
- **Evidence-based explanations** that connect outcomes back to the supplied failure information.

The current scope is deliberately limited to Part I, Sprints 1 and 2. The toolkit can currently validate raw failure descriptions and wrap the original and validated text in an immutable, structured record. Later stages build on this foundation; they are not implemented yet.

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
| Preprocessing and structuring | Part I — Sprint 3 | Not started (placeholder only) |
| Failure classification, anomaly detection, ML analysis, explanations | Later parts | Not started |

Current version: **0.1.0** (pre-alpha).

## Architecture Direction

Responsibilities are separated by module so that later sprints can extend the toolkit without concentrating logic in one place:

| Module | Responsibility |
| --- | --- |
| `fuckkit.models` | Structured data representation (`FailureRecord`). |
| `fuckkit.validation` | Input validation and validation exceptions. |
| `fuckkit.preprocessing` | Reserved for Sprint 3; placeholder only, no functionality yet. |
| `fuckkit.cli` | Reserved for future CLI functionality; only a placeholder `main` entry point exists. |

The `fuck` console script entry point is registered in `pyproject.toml` and points to `fuckkit.cli:main`. It currently prints a notice that the CLI is not implemented yet.

## Technology Choices

- **Python 3.11+** as the minimum supported Python version.
- **Standard library only** for runtime; there are no third-party runtime dependencies.
- **dataclasses** for the immutable `FailureRecord` model.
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
│       ├── preprocessing.py   # Placeholder for Sprint 3
│       └── validation.py      # validate_description and exceptions
├── tests/
│   ├── test_models.py         # FailureRecord tests
│   ├── test_preprocessing.py  # Placeholder for Sprint 3 tests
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

The suite covers input validation (`tests/test_validation.py`) and the data model (`tests/test_models.py`). `tests/test_preprocessing.py` is an intentional placeholder for Sprint 3 and contains no tests yet.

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

`FailureRecord` is an immutable (frozen) dataclass with two fields for this sprint: `original_description` and `validated_description`. It is intentionally extensible for future processing metadata.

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
- Only validation and the `FailureRecord` model are implemented.
- No preprocessing, tokenization, text normalization, keyword extraction, or structuring beyond trimming is implemented.
- No classification, anomaly detection, root-cause analysis, rule engine, machine learning, or explanation features are implemented.
- The `fuck` CLI entry point exists but only prints a placeholder notice; `preprocessing.py` and `tests/test_preprocessing.py` are placeholders.
- `FailureRecord.from_description` is the validated entry point. Direct dataclass construction stores the supplied fields without re-validating them.

## Planned Development Roadmap

| Part | Sprint | Scope | Status |
| --- | --- | --- | --- |
| Part I | Sprint 1 | Project foundation, packaging, test framework | Complete |
| Part I | Sprint 2 | `FailureRecord` data model and input validation | Complete |
| Part I | Sprint 3 | Preprocessing and structuring | Planned — not started |
| Later parts | TBD | Rule-based analysis, classification, anomaly detection, ML analysis, evidence-based explanations, CLI features | Planned — not started |

The roadmap is indicative. Later sprints are defined and authorized separately; nothing beyond Part I, Sprint 2 is implemented in this codebase.
