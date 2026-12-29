"""Unsupervised anomaly detection over failure descriptions.

The detector learns a baseline distribution from caller-supplied reference
descriptions. It is independent from :class:`fuckkit.rules.RuleEngine` and
:class:`fuckkit.ml.MLClassifier`: neither classification engine is invoked,
no classification labels or confidence values are used, and no combined
decision logic exists. Fitting is unsupervised and requires no labels.
"""

from __future__ import annotations

import math
import os
from collections.abc import Iterable
from fractions import Fraction
from pathlib import Path
from typing import Any, TYPE_CHECKING

from ..models import FailureRecord
from ..preprocessing import preprocess
from .config import AnomalyModelConfig
from .data import (
    MIN_REFERENCE_DESCRIPTIONS,
    ReferenceDataset,
    prepare_reference_data,
)
from .dependencies import AnomalyBackend, require_anomaly_dependencies
from .errors import (
    AnomalyConfigurationError,
    AnomalyFeatureError,
    AnomalyFitError,
    AnomalyModelNotTrainedError,
    AnomalyPredictionError,
    InsufficientReferenceDataError,
)
from .features import (
    FEATURE_COUNT,
    _build_centroid,
    _build_reference_features,
    _fit_reference_space,
    _token_equivalence_key,
    _transform_reference_space,
    extract_anomaly_feature_tokens,
)
from .persistence import load_artifact, save_artifact
from .results import (
    DECISION_SCORE_THRESHOLD,
    AnomalyResult,
    AnomalyStatus,
)
from .state import FittedState

if TYPE_CHECKING:
    from collections.abc import Sequence

    from .evaluation import (
        AnomalyEvaluationExample,
        AnomalyEvaluationResult,
    )

__all__ = ["AnomalyDetector"]

_CALIBRATION_FOLD_COUNT = 5


def _deduplicate_reference_tokens(
    descriptions: tuple[str, ...],
) -> list[tuple[str, ...]]:
    """Keep the first description for each token-equivalence class."""
    effective: list[tuple[str, ...]] = []
    seen: set[tuple[str, ...]] = set()
    for index, description in enumerate(descriptions):
        tokens = extract_anomaly_feature_tokens(description)
        if not tokens:
            raise AnomalyFeatureError(
                f"reference description {index} produced no usable "
                "feature tokens after preprocessing"
            )
        key = _token_equivalence_key(tokens)
        if key in seen:
            continue
        seen.add(key)
        effective.append(tokens)
    return effective


def _calibration_folds(
    reference_size: int,
) -> tuple[tuple[int, ...], ...]:
    """Partition reference indices deterministically modulo the fold count."""
    if reference_size <= 0:
        raise ValueError("reference_size must be positive")
    fold_count = min(_CALIBRATION_FOLD_COUNT, reference_size)
    buckets: list[list[int]] = [[] for _ in range(fold_count)]
    for index in range(reference_size):
        buckets[index % fold_count].append(index)
    return tuple(tuple(bucket) for bucket in buckets)


def _calibration_rank(
    reference_size: int,
    contamination: float,
) -> int:
    """Return the one-based ascending order-statistic rank for a tail.

    The ceiling is computed exactly from the decimal string representation of
    ``contamination`` so integer order-statistic boundaries cannot be shifted
    by binary floating-point rounding.
    """
    if reference_size <= 0:
        raise ValueError("reference_size must be positive")
    if not 0.0 < contamination <= 0.5:
        raise ValueError("contamination must be in (0, 0.5]")
    contamination_fraction = Fraction(str(contamination))
    exact_rank = (reference_size + 1) * (
        1 - contamination_fraction
    )
    return min(reference_size, math.ceil(exact_rank))


def _fold_max_samples(
    configured: int | float | str,
    training_size: int,
) -> int | float | str:
    """Cap an integer tree sample limit to a calibration fold's size."""
    if isinstance(configured, int) and not isinstance(configured, bool):
        return min(configured, training_size)
    return configured


def _fit_isolation_model(
    backend: AnomalyBackend,
    *,
    features: Any,
    config: AnomalyModelConfig,
    max_samples: int | float | str,
    context: str,
) -> Any:
    """Fit and validate one isolation forest for fitting or calibration."""
    try:
        model = backend.IsolationForest(
            n_estimators=config.n_estimators,
            max_samples=max_samples,
            contamination=config.contamination,
            random_state=config.random_state,
        )
        model.fit(features)
    except Exception as exc:
        raise AnomalyFitError(
            f"failed to fit anomaly model ({context}): {exc}"
        ) from exc
    try:
        if getattr(model, "n_features_in_", None) != FEATURE_COUNT:
            raise ValueError("unexpected fitted feature dimension")
        offset = float(model.offset_)
        if not math.isfinite(offset):
            raise ValueError("non-finite offset")
    except Exception as exc:
        raise AnomalyFitError(
            f"fitted anomaly model returned invalid output "
            f"({context}): {exc}"
        ) from exc
    return model


def _isolation_scores_for_fit(
    backend: AnomalyBackend,
    model: Any,
    features: Any,
    *,
    expected_count: int,
    context: str,
) -> Any:
    """Return validated ``-score_samples`` isolation scores for fitting."""
    np = backend.numpy
    try:
        scores = -np.asarray(
            model.score_samples(features), dtype=float
        ).ravel()
    except Exception as exc:
        raise AnomalyFitError(
            f"failed to score {context}: {exc}"
        ) from exc
    if scores.shape != (expected_count,) or not bool(
        np.all(np.isfinite(scores))
    ):
        raise AnomalyFitError(
            f"anomaly model returned invalid {context} scores"
        )
    return scores


def _positive_finite_median(
    backend: AnomalyBackend,
    values: Any,
    *,
    context: str,
) -> float:
    """Return a validated positive finite median or raise ``AnomalyFitError``."""
    np = backend.numpy
    array = np.asarray(values, dtype=float).ravel()
    if array.size == 0 or not bool(np.all(np.isfinite(array))):
        raise AnomalyFitError(
            f"{context} must contain finite values"
        )
    median = float(np.median(array))
    if not math.isfinite(median) or median <= 0.0:
        raise AnomalyFitError(
            f"{context} must be finite and positive; got {median!r}"
        )
    return median


def _combined_ratios(
    backend: AnomalyBackend,
    isolation_scores: Any,
    isolation_scale: float,
    profile_novelties: Any,
    novelty_scale: float,
    *,
    expected_count: int,
    context: str,
) -> Any:
    """Combine validated median-normalized component scores with ``max``."""
    np = backend.numpy
    isolation = np.asarray(isolation_scores, dtype=float).ravel()
    novelty = np.asarray(profile_novelties, dtype=float).ravel()
    if (
        isolation.shape != (expected_count,)
        or novelty.shape != (expected_count,)
        or not bool(np.all(np.isfinite(isolation)))
        or not bool(np.all(np.isfinite(novelty)))
        or not math.isfinite(isolation_scale)
        or isolation_scale <= 0.0
        or not math.isfinite(novelty_scale)
        or novelty_scale <= 0.0
    ):
        raise AnomalyFitError(
            f"cannot compute valid {context} combined scores"
        )
    combined = np.maximum(
        isolation / isolation_scale,
        novelty / novelty_scale,
    )
    if combined.shape != (expected_count,) or not bool(
        np.all(np.isfinite(combined))
    ):
        raise AnomalyFitError(
            f"{context} produced invalid combined scores"
        )
    return combined


def _select_calibration_threshold(
    backend: AnomalyBackend,
    oof_scores: Any,
    *,
    reference_size: int,
    contamination: int | float | str,
) -> float:
    """Select the joint calibration threshold from out-of-fold scores."""
    np = backend.numpy
    scores = np.asarray(oof_scores, dtype=float).ravel()
    if scores.shape != (reference_size,) or not bool(
        np.all(np.isfinite(scores))
    ):
        raise AnomalyFitError(
            "calibration produced invalid out-of-fold scores"
        )
    sorted_scores = np.sort(scores)
    if contamination == "auto":
        threshold = float(sorted_scores[-1])
    else:
        rank = _calibration_rank(reference_size, float(contamination))
        if rank < 1 or rank > reference_size:
            raise AnomalyFitError(
                "calibration produced an invalid threshold rank"
            )
        threshold = float(sorted_scores[rank - 1])
    if not math.isfinite(threshold) or threshold <= 0.0:
        raise AnomalyFitError(
            "calibration produced a non-positive or non-finite threshold"
        )
    return threshold


class AnomalyDetector:
    """Unsupervised reference-profile anomaly detector.

    The detector builds one TF-IDF space over token-distinct reference
    descriptions, summarizes each description with full-centroid novelty and
    token rarity using existing preprocessing tokens, and fits a
    scikit-learn ``IsolationForest`` to those profile features. Deterministic
    out-of-fold models calibrate one joint threshold on median-normalized
    combined isolation and profile-novelty scores. Final component thresholds
    are derived from that joint threshold so a score above ``1.0`` is flagged
    as unusual.

    Unusual descriptions deviate from the reference baseline; "anomalous"
    does not mean erroneous, dangerous, severe, causal, or a guaranteed
    real-world false-positive rate. The reference dataset defines what is
    considered typical. Calibration is nominal and assumes exchangeable
    reference and query distributions; out-of-vocabulary or distribution-
    shifted text can behave differently from the calibration folds.

    A newly constructed detector is untrained. Call :meth:`fit` or
    :meth:`load` before :meth:`predict`, :meth:`evaluate`, or :meth:`save`.
    Scikit-learn is imported lazily when fitting, scoring, evaluating, or
    loading.

    Args:
        config: Immutable :class:`AnomalyModelConfig`; defaults to the
            standard reproducible isolation-forest configuration.

    Raises:
        TypeError: If ``config`` is neither ``None`` nor an
            :class:`AnomalyModelConfig`.
    """

    __slots__ = ("_config", "_state")

    def __init__(self, config: AnomalyModelConfig | None = None) -> None:
        if config is None:
            config = AnomalyModelConfig()
        if not isinstance(config, AnomalyModelConfig):
            raise TypeError(
                "config must be an AnomalyModelConfig or None, got "
                f"{type(config).__name__}"
            )
        self._config = config
        self._state: FittedState | None = None

    @property
    def config(self) -> AnomalyModelConfig:
        """The immutable configuration used by this detector."""
        return self._config

    @property
    def is_trained(self) -> bool:
        """Whether the detector currently has a fitted profile."""
        return self._state is not None

    @property
    def reference_size(self) -> int | None:
        """Effective token-distinct reference count, or ``None`` if untrained."""
        if self._state is None:
            return None
        return self._state.reference_size

    @property
    def score_threshold(self) -> float | None:
        """Normalized decision threshold, or ``None`` if untrained."""
        if self._state is None:
            return None
        return DECISION_SCORE_THRESHOLD

    @property
    def isolation_threshold(self) -> float | None:
        """Jointly calibrated isolation boundary, or ``None`` if untrained."""
        if self._state is None:
            return None
        return self._state.isolation_threshold

    @property
    def novelty_threshold(self) -> float | None:
        """Jointly calibrated novelty boundary, or ``None`` if untrained."""
        if self._state is None:
            return None
        return self._state.novelty_threshold

    @property
    def vocabulary_size(self) -> int | None:
        """Fitted feature vocabulary size, or ``None`` if untrained."""
        if self._state is None:
            return None
        return len(self._state.vocabulary)

    @property
    def algorithm(self) -> str:
        """Identifier of the underlying anomaly scoring approach."""
        return "tfidf_profile_isolation_forest"

    def fit(
        self,
        reference_data: (
            Iterable[str | FailureRecord] | ReferenceDataset
        ),
    ) -> AnomalyDetector:
        """Learn a reference profile from unlabelled descriptions.

        Reference entries are validated through the existing validation and
        preprocessing pipeline, de-duplicated exactly and then collapsed by
        token-equivalence deterministically, and checked for a minimum
        effective reference size and usable feature tokens. One TF-IDF space
        is fitted over the effective reference tokens. Deterministic
        out-of-fold models calibrate one joint threshold on median-normalized
        combined scores before the final full-reference model is fitted. No
        labels are accepted or needed, and no classification engine is
        consulted. On validation or fitting failure, any previously fitted
        profile is preserved.

        Args:
            reference_data: Iterable of description strings and/or
                :class:`FailureRecord` values, or a prepared
                :class:`ReferenceDataset`.

        Returns:
            This detector, now trained.

        Raises:
            TypeError: If ``reference_data`` is not a supported iterable.
            ReferenceDataError: If reference data is empty, invalid, or
                insufficient after exact or token-equivalence de-duplication.
            AnomalyFeatureError: If a description has no usable feature
                tokens or the feature profile cannot be created.
            AnomalyConfigurationError: If ``max_samples`` exceeds the
                effective reference count.
            AnomalyFitError: If calibration or the isolation forest cannot be
                fitted, or scales, scores, or thresholds are invalid or
                non-positive.
            AnomalyDependencyError: If scikit-learn is unavailable.
        """
        dataset = prepare_reference_data(reference_data)
        token_lists = _deduplicate_reference_tokens(dataset.descriptions)
        reference_size = len(token_lists)
        if reference_size < MIN_REFERENCE_DESCRIPTIONS:
            raise InsufficientReferenceDataError(
                f"at least {MIN_REFERENCE_DESCRIPTIONS} token-distinct "
                f"reference descriptions are required; got {reference_size} "
                "after token-equivalence de-duplication"
            )

        if (
            isinstance(self._config.max_samples, int)
            and self._config.max_samples > reference_size
        ):
            raise AnomalyConfigurationError(
                f"max_samples ({self._config.max_samples}) must not exceed "
                f"the number of token-distinct reference descriptions "
                f"({reference_size})"
            )

        backend = require_anomaly_dependencies()
        np = backend.numpy
        try:
            vectorizer, vocabulary, matrix = _fit_reference_space(
                backend, token_lists
            )
        except AnomalyFeatureError:
            raise
        except Exception as exc:
            raise AnomalyFitError(
                f"failed to build anomaly feature space: {exc}"
            ) from exc

        try:
            folds = _calibration_folds(reference_size)
            oof_scores = np.empty(reference_size, dtype=float)
            for fold_index, held_out in enumerate(folds):
                held_out_set = set(held_out)
                training_indices = tuple(
                    index
                    for index in range(reference_size)
                    if index not in held_out_set
                )
                training_tokens = [
                    token_lists[index] for index in training_indices
                ]
                held_out_tokens = [
                    token_lists[index] for index in held_out
                ]
                fold_centroid = _build_centroid(
                    backend,
                    matrix,
                    row_indices=training_indices,
                )
                fold_training_features = _build_reference_features(
                    backend,
                    vectorizer=vectorizer,
                    vocabulary=vocabulary,
                    centroid=fold_centroid,
                    reference_size=reference_size,
                    token_lists=training_tokens,
                )
                fold_held_out_features = _build_reference_features(
                    backend,
                    vectorizer=vectorizer,
                    vocabulary=vocabulary,
                    centroid=fold_centroid,
                    reference_size=reference_size,
                    token_lists=held_out_tokens,
                )
                fold_model = _fit_isolation_model(
                    backend,
                    features=fold_training_features,
                    config=self._config,
                    max_samples=_fold_max_samples(
                        self._config.max_samples,
                        len(training_indices),
                    ),
                    context=f"calibration fold {fold_index + 1}",
                )
                fold_training_isolation = _isolation_scores_for_fit(
                    backend,
                    fold_model,
                    fold_training_features,
                    expected_count=len(training_indices),
                    context=(
                        f"calibration fold {fold_index + 1} training"
                    ),
                )
                fold_held_out_isolation = _isolation_scores_for_fit(
                    backend,
                    fold_model,
                    fold_held_out_features,
                    expected_count=len(held_out),
                    context=(
                        f"calibration fold {fold_index + 1} held-out"
                    ),
                )
                fold_isolation_scale = _positive_finite_median(
                    backend,
                    fold_training_isolation,
                    context=(
                        "calibration fold "
                        f"{fold_index + 1} isolation-score median"
                    ),
                )
                fold_training_novelties = np.max(
                    fold_training_features, axis=1
                )
                fold_held_out_novelties = np.max(
                    fold_held_out_features, axis=1
                )
                fold_novelty_scale = _positive_finite_median(
                    backend,
                    fold_training_novelties,
                    context=(
                        "calibration fold "
                        f"{fold_index + 1} profile-novelty median"
                    ),
                )
                fold_combined = _combined_ratios(
                    backend,
                    fold_held_out_isolation,
                    fold_isolation_scale,
                    fold_held_out_novelties,
                    fold_novelty_scale,
                    expected_count=len(held_out),
                    context=(
                        f"calibration fold {fold_index + 1} held-out"
                    ),
                )
                oof_scores[np.asarray(held_out, dtype=int)] = (
                    fold_combined
                )

            calibration_threshold = _select_calibration_threshold(
                backend,
                oof_scores,
                reference_size=reference_size,
                contamination=self._config.contamination,
            )

            final_centroid = _build_centroid(backend, matrix)
            final_features = _build_reference_features(
                backend,
                vectorizer=vectorizer,
                vocabulary=vocabulary,
                centroid=final_centroid,
                reference_size=reference_size,
                token_lists=token_lists,
            )
            model = _fit_isolation_model(
                backend,
                features=final_features,
                config=self._config,
                max_samples=self._config.max_samples,
                context="final model",
            )
            final_isolation_scores = _isolation_scores_for_fit(
                backend,
                model,
                final_features,
                expected_count=reference_size,
                context="final reference",
            )
            final_profile_novelties = np.max(final_features, axis=1)
            final_isolation_median = _positive_finite_median(
                backend,
                final_isolation_scores,
                context="final reference isolation-score median",
            )
            final_novelty_median = _positive_finite_median(
                backend,
                final_profile_novelties,
                context="final reference profile-novelty median",
            )
            isolation_threshold = (
                final_isolation_median * calibration_threshold
            )
            novelty_threshold = (
                final_novelty_median * calibration_threshold
            )
        except (AnomalyFeatureError, AnomalyFitError):
            raise
        except Exception as exc:
            raise AnomalyFitError(
                f"failed to calibrate anomaly model: {exc}"
            ) from exc

        if (
            not math.isfinite(isolation_threshold)
            or isolation_threshold <= 0.0
            or not math.isfinite(novelty_threshold)
            or novelty_threshold <= 0.0
        ):
            raise AnomalyFitError(
                "anomaly profile produced invalid decision thresholds"
            )

        state = FittedState(
            vectorizer=vectorizer,
            model=model,
            centroid=final_centroid,
            vocabulary=vocabulary,
            isolation_threshold=isolation_threshold,
            novelty_threshold=novelty_threshold,
            reference_size=reference_size,
        )
        self._state = state
        return self

    def predict(self, source: str | FailureRecord) -> AnomalyResult:
        """Score one description against the learned reference profile.

        The input is validated and preprocessed using the existing pipeline,
        then transformed with the already fitted vectorizer and profile. No
        new vectorizer or model is fitted during prediction. Higher anomaly
        scores mean greater deviation from the reference profile; the score
        is not a probability, severity, or root-cause claim.

        Args:
            source: Failure description string or :class:`FailureRecord`.

        Returns:
            An immutable :class:`AnomalyResult` with the original
            description, normal/anomaly status, normalized anomaly score,
            decision threshold, component diagnostics, configuration, and
            reference size.

        Raises:
            AnomalyModelNotTrainedError: If the detector is untrained.
            TypeError: If ``source`` is not a string or ``FailureRecord``.
            DescriptionValidationError: If the description is invalid.
            AnomalyFeatureError: If the description has no usable feature
                tokens or transformation fails.
            AnomalyPredictionError: If the fitted model returns invalid
                output.
            AnomalyDependencyError: If scikit-learn is unavailable.
        """
        state = self._state
        if state is None:
            raise AnomalyModelNotTrainedError(
                "anomaly detector is not trained; call fit() or load() "
                "before predict()"
            )
        preprocessing_result = preprocess(source)
        backend = require_anomaly_dependencies()
        try:
            features = _transform_reference_space(
                backend, state, preprocessing_result
            )
        except AnomalyFeatureError:
            raise
        except Exception as exc:
            raise AnomalyFeatureError(
                "failed to transform description into anomaly features: "
                f"{exc}"
            ) from exc

        try:
            raw_scores = state.model.score_samples(features)
            score_array = backend.numpy.asarray(
                raw_scores, dtype=float
            ).ravel()
            if score_array.size != 1:
                raise ValueError("expected exactly one anomaly score")
            isolation_score = -float(score_array[0])
        except Exception as exc:
            raise AnomalyPredictionError(
                f"anomaly scoring failed: {exc}"
            ) from exc
        if not math.isfinite(isolation_score):
            raise AnomalyPredictionError(
                "anomaly model returned a non-finite score"
            )

        feature_array = backend.numpy.asarray(features, dtype=float)
        if feature_array.shape != (1, FEATURE_COUNT) or not bool(
            backend.numpy.all(backend.numpy.isfinite(feature_array))
        ):
            raise AnomalyFeatureError(
                "description produced invalid profile features"
            )
        profile_novelty = float(feature_array[0].max())
        profile_novelty = min(1.0, max(0.0, profile_novelty))
        isolation_ratio = isolation_score / state.isolation_threshold
        novelty_ratio = profile_novelty / state.novelty_threshold
        anomaly_score = max(isolation_ratio, novelty_ratio)
        if not math.isfinite(anomaly_score):
            raise AnomalyPredictionError(
                "anomaly model returned a non-finite normalized score"
            )
        threshold = DECISION_SCORE_THRESHOLD
        status = (
            AnomalyStatus.ANOMALY
            if anomaly_score > threshold
            else AnomalyStatus.NORMAL
        )
        return AnomalyResult(
            original_description=preprocessing_result.original_description,
            status=status,
            anomaly_score=anomaly_score,
            score_threshold=threshold,
            config=self._config,
            reference_size=state.reference_size,
            isolation_score=isolation_score,
            isolation_threshold=state.isolation_threshold,
            profile_novelty=profile_novelty,
            novelty_threshold=state.novelty_threshold,
        )

    def evaluate(
        self,
        examples: (
            Sequence[AnomalyEvaluationExample]
            | Iterable[AnomalyEvaluationExample]
        ),
    ) -> AnomalyEvaluationResult:
        """Evaluate anomaly decisions on independently labelled examples.

        Metrics are computed only when the caller supplies examples with
        independently known binary anomaly labels. The detector is not
        refitted, and its existing thresholds are applied unchanged. Calling
        this method without labelled examples is not possible; no training
        scores or manufactured classification metrics are produced.

        Args:
            examples: Iterable of :class:`AnomalyEvaluationExample` values.

        Returns:
            An immutable :class:`AnomalyEvaluationResult` with precision,
            recall, F1, confusion matrix, ROC-AUC, and average precision for
            the anomaly class.

        Raises:
            AnomalyModelNotTrainedError: If the detector is untrained.
            TypeError: If ``examples`` is not an iterable of examples.
            AnomalyEvaluationDataError: If examples are invalid, empty,
                contradictory, or do not include both normal and anomalous
                labels.
        """
        from .evaluation import evaluate_anomaly_detector

        return evaluate_anomaly_detector(self, examples)

    def save(
        self,
        path: str | os.PathLike[str],
        *,
        overwrite: bool = False,
    ) -> Path:
        """Explicitly save the trained anomaly model artifact to ``path``.

        No default location exists and nothing is saved automatically.
        Existing files are protected unless ``overwrite=True`` is passed.

        Args:
            path: Explicit destination file path.
            overwrite: Set ``True`` to deliberately replace an existing file.

        Returns:
            The path written.

        Raises:
            AnomalyModelNotTrainedError: If the detector is untrained.
            TypeError: If ``path`` or ``overwrite`` has an invalid type.
            AnomalySaveError: If writing is refused or fails.
        """
        if self._state is None:
            raise AnomalyModelNotTrainedError(
                "anomaly detector is not trained; fit or load a model "
                "before saving"
            )
        return save_artifact(
            path,
            config=self._config,
            state=self._state,
            overwrite=overwrite,
        )

    @classmethod
    def load(cls, path: str | os.PathLike[str]) -> AnomalyDetector:
        """Load a trusted local anomaly artifact saved by :meth:`save`.

        Warning:
            Model artifacts use pickle internally. Only load files you
            created yourself or otherwise trust; never load untrusted files.

        Args:
            path: Explicit path to a trusted local anomaly artifact.

        Returns:
            A trained :class:`AnomalyDetector` restored from the artifact.

        Raises:
            TypeError: If ``path`` has an invalid type.
            AnomalyDependencyError: If scikit-learn is unavailable.
            AnomalyLoadError: If the artifact is missing, incompatible,
                corrupted, or invalid.
        """
        config, state = load_artifact(path)
        detector = cls(config)
        detector._state = state
        return detector
