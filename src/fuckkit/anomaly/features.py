"""Preprocessing-based TF-IDF profile features for anomaly detection.

Anomaly features reuse the existing preprocessing pipeline: ``preprocess()``
produces keywords, and each whole token is case-folded for case-insensitive
comparison. Technical punctuation, digits, identifiers, and connectors remain
inside the token, preserving terms such as ``HTTP``/``404``,
``ERR_CONNECTION_RESET``, ``SQLSTATE[08006]``, ``NullPointerException``,
``timeout=5000ms``, and ``10.0.0.1``.

Each description is represented for isolation-forest scoring by two bounded
profile features derived from the reference-fitted TF-IDF space. With
effective reference size ``N`` and ``w_unseen = log(1 + N) + 1``, a token
count ``n_t`` has known-token weight ``a_t = n_t * idf_t`` for vocabulary
tokens; unseen tokens occupy an implicit orthogonal subspace with weight
``n_t * w_unseen``. Let ``R`` be the Euclidean norm of the combined known and
unseen weighted vector and ``d_K`` the dot product of the known weights with
the normalized full-reference centroid.

1. ``centroid_novelty``: ``1 - clip(d_K / R, 0, 1)`` (``1`` when ``R = 0``).
   Training and inference use the same full-centroid transform; there is no
   leave-one-out construction. Out-of-vocabulary tokens therefore cannot
   reduce centroid novelty by diluting only the known-token vector.
2. ``token_rarity``: ``clip(sum_t w_R(t) / (len(tokens) * w_unseen), 0, 1)``,
   where ``w_R(t)`` is the known weight ``a_t`` or unseen weight
   ``n_t * w_unseen``.

The same fitted vectorizer, vocabulary, IDF weights, centroid, and feature
function are used for training and inference. Prediction never fits a new
vectorizer or centroid.
"""

from __future__ import annotations

import math
from typing import Any

from ..models import FailureRecord
from ..preprocessing import PreprocessingResult, _casefolded_keywords
from .dependencies import AnomalyBackend
from .errors import AnomalyFeatureError
from .state import FittedState

__all__ = ["extract_anomaly_feature_tokens"]

FEATURE_COUNT = 2
"""Number of profile features supplied to the isolation forest."""


def extract_anomaly_feature_tokens(
    source: str | FailureRecord,
) -> tuple[str, ...]:
    """Convert a failure description into deterministic anomaly tokens.

    The description is validated and preprocessed with the existing
    :func:`fuckkit.preprocessing.preprocess` pipeline. Keywords are
    case-folded and returned as whole tokens in first-occurrence order.

    Args:
        source: Failure description string or :class:`FailureRecord`.

    Returns:
        An immutable tuple of lowercase whole-token features.

    Raises:
        TypeError: If ``source`` is neither a string nor a ``FailureRecord``.
        DescriptionValidationError: If the description fails validation.
    """
    return _casefolded_keywords(source)


def _token_equivalence_key(tokens: tuple[str, ...]) -> tuple[str, ...]:
    """Return the order-insensitive canonical key for token deduplication."""
    return tuple(sorted(tokens))


class _TokenSequenceAnalyzer:
    """Picklable analyzer over space-separated preprocessing tokens.

    Tokens produced by preprocessing never contain whitespace, so joining
    validated case-folded tokens with single spaces is reversible. Both
    fitting and prediction encode tokens with the same helper, avoiding a
    second preprocessing pass inside scikit-learn.
    """

    def __call__(self, encoded_tokens: str) -> tuple[str, ...]:
        return tuple(encoded_tokens.split(" "))


def _encode_tokens(tokens: tuple[str, ...]) -> str:
    """Encode case-folded preprocessing tokens for the fitted vectorizer."""
    return " ".join(tokens)


def _validate_feature_space(
    backend: AnomalyBackend,
    *,
    vectorizer: Any,
    vocabulary: frozenset[str],
    centroid: Any,
) -> tuple[dict[str, int], Any, Any]:
    """Validate fitted vectorizer and centroid components once."""
    if len(vocabulary) == 0:
        raise AnomalyFeatureError("fitted anomaly vocabulary is empty")
    vocabulary_map = getattr(vectorizer, "vocabulary_", None)
    idf_values = getattr(vectorizer, "idf_", None)
    if not isinstance(vocabulary_map, dict) or not vocabulary_map:
        raise AnomalyFeatureError(
            "fitted vectorizer has an invalid vocabulary"
        )
    if set(vocabulary_map) != set(vocabulary):
        raise AnomalyFeatureError(
            "fitted vocabulary does not match the vectorizer vocabulary"
        )
    np = backend.numpy
    try:
        idf_array = np.asarray(idf_values, dtype=float).ravel()
        centroid_array = np.asarray(centroid, dtype=float).ravel()
    except (TypeError, ValueError) as exc:
        raise AnomalyFeatureError(
            "fitted feature space contains non-numeric values"
        ) from exc
    expected_size = len(vocabulary)
    if idf_array.shape != (expected_size,) or not bool(
        np.all(np.isfinite(idf_array))
    ):
        raise AnomalyFeatureError("fitted TF-IDF weights are invalid")
    if bool(np.any(idf_array <= 0.0)):
        raise AnomalyFeatureError(
            "fitted TF-IDF weights must be positive"
        )
    if centroid_array.shape != (expected_size,) or not bool(
        np.all(np.isfinite(centroid_array))
    ):
        raise AnomalyFeatureError(
            "fitted TF-IDF centroid has invalid shape or values"
        )
    centroid_norm = float(np.linalg.norm(centroid_array))
    if not math.isfinite(centroid_norm) or centroid_norm <= 0.0:
        raise AnomalyFeatureError(
            "fitted TF-IDF centroid is not usable"
        )
    return vocabulary_map, idf_array, centroid_array


def _transformed_known_cosine(
    backend: AnomalyBackend,
    *,
    vectorizer: Any,
    centroid: Any,
    expected_feature_count: int,
    tokens: tuple[str, ...],
) -> float:
    """Return the fitted vectorizer's normalized known-token cosine to centroid."""
    np = backend.numpy
    try:
        query = vectorizer.transform([_encode_tokens(tokens)])
    except Exception as exc:
        raise AnomalyFeatureError(
            f"failed to transform description tokens: {exc}"
        ) from exc
    if query.shape != (1, expected_feature_count):
        raise AnomalyFeatureError(
            "transformed feature vector has an unexpected shape"
        )
    try:
        dots = np.asarray(query @ centroid, dtype=float).ravel()
    except Exception as exc:
        raise AnomalyFeatureError(
            f"failed to compare transformed tokens with centroid: {exc}"
        ) from exc
    if dots.shape != (1,) or not bool(np.all(np.isfinite(dots))):
        raise AnomalyFeatureError(
            "transformed feature vector produced a non-finite centroid "
            "similarity"
        )
    return float(dots[0])


def _compute_features_for_tokens(
    backend: AnomalyBackend,
    *,
    vocabulary_map: dict[str, int],
    idf_values: Any,
    reference_size: int,
    tokens: tuple[str, ...],
    known_cosine: float,
) -> Any:
    """Compute the two profile features with a validated fitted space."""
    if not tokens:
        raise AnomalyFeatureError(
            "description produced no usable feature tokens after "
            "preprocessing"
        )
    if reference_size <= 0:
        raise AnomalyFeatureError(
            "reference size must be positive for feature computation"
        )
    if not math.isfinite(known_cosine):
        raise AnomalyFeatureError(
            "centroid similarity must be finite"
        )
    np = backend.numpy
    unseen_weight = math.log(1.0 + reference_size) + 1.0
    counts: dict[str, int] = {}
    for token in tokens:
        counts[token] = counts.get(token, 0) + 1

    known_norm_sq = 0.0
    unseen_norm_sq = 0.0
    rarity_sum = 0.0
    for token, count in counts.items():
        index = vocabulary_map.get(token)
        if index is None:
            raw_weight = count * unseen_weight
            unseen_norm_sq += raw_weight * raw_weight
            rarity_sum += raw_weight
        else:
            if (
                isinstance(index, bool)
                or not isinstance(index, int)
                or index < 0
                or index >= idf_values.shape[0]
            ):
                raise AnomalyFeatureError(
                    "fitted vectorizer vocabulary contains an invalid index"
                )
            weight = float(idf_values[index])
            raw_weight = count * weight
            known_norm_sq += raw_weight * raw_weight
            rarity_sum += raw_weight

    total_norm_sq = known_norm_sq + unseen_norm_sq
    if not math.isfinite(total_norm_sq) or total_norm_sq < 0.0:
        raise AnomalyFeatureError(
            "description produced a non-finite TF-IDF norm"
        )
    if total_norm_sq > 0.0:
        known_norm = math.sqrt(known_norm_sq)
        if known_norm <= 0.0:
            similarity = 0.0
        else:
            similarity = (
                known_cosine
                * (known_norm / math.sqrt(total_norm_sq))
            )
        if not math.isfinite(similarity):
            raise AnomalyFeatureError(
                "description produced a non-finite centroid similarity"
            )
        centroid_novelty = 1.0 - min(1.0, max(0.0, similarity))
    else:
        centroid_novelty = 1.0

    token_rarity = rarity_sum / (len(tokens) * unseen_weight)
    token_rarity = min(1.0, max(0.0, token_rarity))
    if not math.isfinite(centroid_novelty) or not math.isfinite(
        token_rarity
    ):
        raise AnomalyFeatureError(
            "description produced non-finite feature values"
        )
    features = np.array([[centroid_novelty, token_rarity]], dtype=float)
    if features.shape != (1, FEATURE_COUNT) or not bool(
        np.all(np.isfinite(features))
    ):
        raise AnomalyFeatureError(
            "description produced invalid profile features"
        )
    return features


def _fit_reference_space(
    backend: AnomalyBackend,
    token_lists: list[tuple[str, ...]],
) -> tuple[Any, frozenset[str], Any]:
    """Fit the shared TF-IDF vectorizer over effective reference tokens."""
    np = backend.numpy
    if not token_lists:
        raise AnomalyFeatureError(
            "reference profile must contain tokenized descriptions"
        )
    encoded_documents = [_encode_tokens(tokens) for tokens in token_lists]
    vectorizer = backend.TfidfVectorizer(
        analyzer=_TokenSequenceAnalyzer(),
        lowercase=False,
        token_pattern=None,
    )
    matrix = vectorizer.fit_transform(encoded_documents)
    vocabulary_map = vectorizer.vocabulary_
    vocabulary = frozenset(vocabulary_map)
    if not vocabulary:
        raise AnomalyFeatureError(
            "reference descriptions produced an empty feature vocabulary"
        )
    count = len(token_lists)
    if matrix.shape != (count, len(vocabulary)):
        raise AnomalyFeatureError(
            "fitted feature matrix has an unexpected shape"
        )
    idf_values = np.asarray(vectorizer.idf_, dtype=float).ravel()
    if idf_values.shape != (len(vocabulary),) or not bool(
        np.all(np.isfinite(idf_values))
    ):
        raise AnomalyFeatureError("fitted TF-IDF weights are invalid")
    if bool(np.any(idf_values <= 0.0)):
        raise AnomalyFeatureError(
            "fitted TF-IDF weights must be positive"
        )
    return vectorizer, vocabulary, matrix


def _build_centroid(
    backend: AnomalyBackend,
    matrix: Any,
    *,
    row_indices: tuple[int, ...] | None = None,
) -> Any:
    """Build a normalized centroid from selected reference matrix rows."""
    np = backend.numpy
    try:
        if row_indices is None:
            selected = matrix
        else:
            if not row_indices:
                raise AnomalyFeatureError(
                    "reference centroid requires at least one row"
                )
            indices = np.asarray(row_indices, dtype=int)
            selected = matrix[indices]
        total = np.asarray(selected.sum(axis=0), dtype=float).ravel()
    except AnomalyFeatureError:
        raise
    except Exception as exc:
        raise AnomalyFeatureError(
            f"failed to sum reference TF-IDF rows: {exc}"
        ) from exc
    if total.shape != (matrix.shape[1],):
        raise AnomalyFeatureError(
            "reference centroid has an unexpected shape"
        )
    total_norm = float(np.linalg.norm(total))
    if (
        not bool(np.all(np.isfinite(total)))
        or not math.isfinite(total_norm)
        or total_norm <= 0.0
    ):
        raise AnomalyFeatureError(
            "reference profile has no usable TF-IDF representation"
        )
    centroid = total / total_norm
    centroid_norm = float(np.linalg.norm(centroid))
    if (
        not bool(np.all(np.isfinite(centroid)))
        or not math.isfinite(centroid_norm)
        or abs(centroid_norm - 1.0) > 1e-6
    ):
        raise AnomalyFeatureError(
            "reference profile centroid is invalid"
        )
    return centroid


def _build_reference_features(
    backend: AnomalyBackend,
    *,
    vectorizer: Any,
    vocabulary: frozenset[str],
    centroid: Any,
    reference_size: int,
    token_lists: list[tuple[str, ...]],
) -> Any:
    """Compute full-centroid profile features for reference descriptions."""
    if not token_lists:
        raise AnomalyFeatureError(
            "reference profile must contain tokenized descriptions"
        )
    vocabulary_map, idf_values, centroid_array = _validate_feature_space(
        backend,
        vectorizer=vectorizer,
        vocabulary=vocabulary,
        centroid=centroid,
    )
    np = backend.numpy
    features = np.empty((len(token_lists), FEATURE_COUNT), dtype=float)
    for row_index, tokens in enumerate(token_lists):
        known_cosine = _transformed_known_cosine(
            backend,
            vectorizer=vectorizer,
            centroid=centroid_array,
            expected_feature_count=len(vocabulary),
            tokens=tokens,
        )
        row = _compute_features_for_tokens(
            backend,
            vocabulary_map=vocabulary_map,
            idf_values=idf_values,
            reference_size=reference_size,
            tokens=tokens,
            known_cosine=known_cosine,
        )
        features[row_index] = row[0]
    if features.shape != (len(token_lists), FEATURE_COUNT):
        raise AnomalyFeatureError(
            "reference profile produced an unexpected feature shape"
        )
    if not bool(np.all(np.isfinite(features))):
        raise AnomalyFeatureError(
            "reference profile produced non-finite feature values"
        )
    return features


def _compute_profile_features(
    backend: AnomalyBackend,
    *,
    vectorizer: Any,
    centroid: Any,
    vocabulary: frozenset[str],
    reference_size: int,
    tokens: tuple[str, ...],
) -> Any:
    """Compute profile features for one description with fitted components."""
    vocabulary_map, idf_values, centroid_array = _validate_feature_space(
        backend,
        vectorizer=vectorizer,
        vocabulary=vocabulary,
        centroid=centroid,
    )
    known_cosine = _transformed_known_cosine(
        backend,
        vectorizer=vectorizer,
        centroid=centroid_array,
        expected_feature_count=len(vocabulary),
        tokens=tokens,
    )
    return _compute_features_for_tokens(
        backend,
        vocabulary_map=vocabulary_map,
        idf_values=idf_values,
        reference_size=reference_size,
        tokens=tokens,
        known_cosine=known_cosine,
    )


def _transform_reference_space(
    backend: AnomalyBackend,
    state: FittedState,
    preprocessing_result: PreprocessingResult,
) -> Any:
    """Project one validated description with the fitted profile space."""
    tokens = tuple(
        keyword.casefold()
        for keyword in preprocessing_result.keywords
    )
    return _compute_profile_features(
        backend,
        vectorizer=state.vectorizer,
        centroid=state.centroid,
        vocabulary=state.vocabulary,
        reference_size=state.reference_size,
        tokens=tokens,
    )
