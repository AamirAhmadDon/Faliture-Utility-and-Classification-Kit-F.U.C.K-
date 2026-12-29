"""Lazy access to optional scikit-learn dependencies.

Nothing in the ML package imports scikit-learn at module import time. The
backend is loaded only when training, splitting, evaluation, or artifact
loading actually needs it, so the base package continues to work without the
optional ``ml`` extra installed.
"""

from __future__ import annotations

import inspect
from dataclasses import dataclass
from typing import Any

from .config import MLModelConfig
from .errors import MLDependencyError

_INSTALL_MESSAGE = (
    "The FUCK machine-learning engine requires optional scikit-learn "
    "dependencies. Install them with: python -m pip install -e \".[ml]\""
)


@dataclass(frozen=True, slots=True)
class SklearnBackend:
    """Imported scikit-learn objects needed by the ML engine."""

    Pipeline: Any
    TfidfVectorizer: Any
    LogisticRegression: Any
    train_test_split: Any
    accuracy_score: Any
    precision_recall_fscore_support: Any
    confusion_matrix: Any


def require_ml_dependencies() -> SklearnBackend:
    """Import and return the optional scikit-learn backend.

    Raises:
        MLDependencyError: If scikit-learn is unavailable or cannot be
            imported.
    """
    try:
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import (
            accuracy_score,
            confusion_matrix,
            precision_recall_fscore_support,
        )
        from sklearn.model_selection import train_test_split
        from sklearn.pipeline import Pipeline
    except ImportError as exc:
        raise MLDependencyError(_INSTALL_MESSAGE) from exc

    return SklearnBackend(
        Pipeline=Pipeline,
        TfidfVectorizer=TfidfVectorizer,
        LogisticRegression=LogisticRegression,
        train_test_split=train_test_split,
        accuracy_score=accuracy_score,
        precision_recall_fscore_support=precision_recall_fscore_support,
        confusion_matrix=confusion_matrix,
    )


def build_pipeline(
    config: MLModelConfig,
    *,
    random_state: int | None,
) -> Any:
    """Build an unfitted TF-IDF + logistic-regression sklearn Pipeline."""
    from .features import _FeatureAnalyzer

    backend = require_ml_dependencies()
    vectorizer = backend.TfidfVectorizer(
        analyzer=_FeatureAnalyzer(config.ngram_range),
        lowercase=False,
        token_pattern=None,
        max_features=config.max_features,
    )
    classifier_parameters: dict[str, Any] = {
        "class_weight": config.class_weight,
        "max_iter": config.max_iter,
        "random_state": random_state,
        "solver": "lbfgs",
    }
    signature = inspect.signature(backend.LogisticRegression)
    if "alpha" in signature.parameters:
        # scikit-learn 1.10+ replaced C with alpha = 1 / C.
        classifier_parameters["alpha"] = 1.0 / config.C
    else:
        classifier_parameters["C"] = config.C
    classifier = backend.LogisticRegression(**classifier_parameters)
    return backend.Pipeline(
        [
            ("tfidf", vectorizer),
            ("classifier", classifier),
        ]
    )
