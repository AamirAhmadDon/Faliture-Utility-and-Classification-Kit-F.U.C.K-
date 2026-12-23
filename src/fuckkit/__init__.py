"""FUCK™ — Failure Understanding & Classification Kit.

A general-purpose, modular toolkit for understanding and classifying failures
across software, infrastructure, industrial, network, and database systems.
"""

from __future__ import annotations

from .models import FailureRecord
from .preprocessing import (
    DEFAULT_STOPWORDS,
    PreprocessingResult,
    extract_keywords,
    normalize_description,
    preprocess,
    tokenize,
)
from .validation import (
    MAX_DESCRIPTION_LENGTH,
    DescriptionTooLongError,
    DescriptionValidationError,
    EmptyDescriptionError,
    NonAlphanumericDescriptionError,
    validate_description,
)

__version__ = "0.1.0"

__all__ = [
    "DEFAULT_STOPWORDS",
    "MAX_DESCRIPTION_LENGTH",
    "DescriptionTooLongError",
    "DescriptionValidationError",
    "EmptyDescriptionError",
    "FailureRecord",
    "NonAlphanumericDescriptionError",
    "PreprocessingResult",
    "__version__",
    "extract_keywords",
    "normalize_description",
    "preprocess",
    "tokenize",
    "validate_description",
]
