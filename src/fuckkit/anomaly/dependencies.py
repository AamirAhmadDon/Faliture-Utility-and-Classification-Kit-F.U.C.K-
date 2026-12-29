"""Lazy access to optional scikit-learn dependencies.

Nothing in the anomaly package imports scikit-learn or NumPy at module import
time. The backend is loaded only when a detector is fitted, predicts, loads an
artifact, or evaluates independently labelled examples. The anomaly engine
shares the optional ``ml`` extra with the supervised ML engine.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .errors import AnomalyDependencyError

_INSTALL_MESSAGE = (
    "The FUCK anomaly detection engine requires optional scikit-learn "
    "dependencies. Install them with: python -m pip install -e \".[ml]\""
)


@dataclass(frozen=True, slots=True)
class AnomalyBackend:
    """Imported optional objects needed by the anomaly engine."""

    numpy: Any
    TfidfVectorizer: Any
    IsolationForest: Any
    issparse: Any
    precision_recall_fscore_support: Any
    confusion_matrix: Any
    roc_auc_score: Any
    average_precision_score: Any


def require_anomaly_dependencies() -> AnomalyBackend:
    """Import and return the optional anomaly detection backend.

    Raises:
        AnomalyDependencyError: If scikit-learn or its numeric dependencies
            are unavailable.
    """
    try:
        import numpy as np
        from scipy.sparse import issparse
        from sklearn.ensemble import IsolationForest
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.metrics import (
            average_precision_score,
            confusion_matrix,
            precision_recall_fscore_support,
            roc_auc_score,
        )
    except ImportError as exc:
        raise AnomalyDependencyError(_INSTALL_MESSAGE) from exc

    return AnomalyBackend(
        numpy=np,
        TfidfVectorizer=TfidfVectorizer,
        IsolationForest=IsolationForest,
        issparse=issparse,
        precision_recall_fscore_support=precision_recall_fscore_support,
        confusion_matrix=confusion_matrix,
        roc_auc_score=roc_auc_score,
        average_precision_score=average_precision_score,
    )
