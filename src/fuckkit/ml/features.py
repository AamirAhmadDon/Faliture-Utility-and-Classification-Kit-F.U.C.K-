"""Feature extraction adapter over the deterministic preprocessing pipeline.

ML features are whole-token sequences produced from
:func:`fuckkit.preprocessing.preprocess`. Tokens are case-folded only; internal
technical punctuation, digits, identifiers, and connectors remain intact so
tokens such as ``HTTP``/``404``, ``ERR_CONNECTION_RESET``,
``SQLSTATE[08006]``, ``NullPointerException``, ``timeout=5000ms``, and
``10.0.0.1`` are preserved as distinct features.
"""

from __future__ import annotations

from ..models import FailureRecord
from ..preprocessing import _casefolded_keywords

__all__ = ["extract_feature_tokens"]


def extract_feature_tokens(
    source: str | FailureRecord,
) -> tuple[str, ...]:
    """Convert a failure description into deterministic feature tokens.

    The description is validated and preprocessed using the existing
    preprocessing pipeline. Feature tokens come from
    ``PreprocessingResult.keywords``: stopwords are removed, duplicate
    keywords are collapsed, and each whole technical token is case-folded for
    case-insensitive learning. The original spelling and punctuation inside a
    token are otherwise preserved.

    Args:
        source: Failure description string or :class:`FailureRecord`.

    Returns:
        An immutable tuple of lowercase whole-token features in
        first-occurrence order.

    Raises:
        TypeError: If ``source`` is neither a string nor a
            :class:`FailureRecord`.
        DescriptionValidationError: If the description fails validation.
    """
    return _casefolded_keywords(source)


class _FeatureAnalyzer:
    """Picklable callable analyzer producing token n-grams from keywords.

    scikit-learn ignores ``ngram_range`` when a custom callable analyzer is
    supplied, so n-gram expansion is performed here to keep the configured
    behavior explicit and serializable with the pipeline.
    """

    def __init__(self, ngram_range: tuple[int, int] = (1, 1)) -> None:
        self.ngram_range = ngram_range

    def __call__(self, source: str) -> tuple[str, ...]:
        tokens = extract_feature_tokens(source)
        min_n, max_n = self.ngram_range
        if min_n == 1 and max_n == 1:
            return tokens
        features: list[str] = []
        for n in range(min_n, max_n + 1):
            if n == 1:
                features.extend(tokens)
                continue
            for start in range(len(tokens) - n + 1):
                features.append(" ".join(tokens[start:start + n]))
        return tuple(features)
