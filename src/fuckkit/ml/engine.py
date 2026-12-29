"""Supervised machine-learning classifier for FUCK™.

The classifier is deliberately independent from the deterministic
:class:`fuckkit.rules.RuleEngine`: it learns only from caller-supplied
labelled examples and uses the existing preprocessing pipeline for feature
extraction. It performs no hybrid rule/ML coordination and no automatic
saving.
"""

from __future__ import annotations

import os
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from ..models import FailureRecord
from ..preprocessing import preprocess
from .config import (
    DEFAULT_RANDOM_STATE,
    MLModelConfig,
    validate_random_state,
)
from .data import (
    TrainingDataset,
    TrainingExample,
    prepare_training_data,
)
from .dependencies import build_pipeline
from .errors import (
    ModelNotTrainedError,
    PredictionError,
    TrainingDataError,
)
from .evaluation import (
    EvaluationResult,
    _build_evaluation_result,
    split_training_data,
)
from .persistence import load_artifact, save_artifact
from .results import ClassProbability, PredictionResult

__all__ = ["MLClassifier"]


def _coerce_training_dataset(
    training_data: Iterable[TrainingExample] | TrainingDataset,
) -> TrainingDataset:
    if isinstance(training_data, TrainingDataset):
        return prepare_training_data(training_data.examples)
    return prepare_training_data(training_data)


class MLClassifier:
    """Independent supervised failure-category classifier.

    The default model is a reusable scikit-learn ``Pipeline`` combining
    TF-IDF features extracted through FUCK's existing preprocessing pipeline
    with an L2-regularized logistic regression classifier. Training data must
    use the built-in :class:`fuckkit.default_rules.FailureCategory` labels.
    No predictions are hardcoded, and the rule engine is never consulted.

    A newly constructed classifier is untrained. Call :meth:`fit` or
    :meth:`fit_and_evaluate` to train it, or :meth:`load` to restore a
    previously saved artifact. Scikit-learn is imported lazily, so creating
    or inspecting an instance works even when the optional ``ml`` extra is not
    installed; training, splitting, evaluation, and artifact loading raise
    :class:`fuckkit.ml.MLDependencyError` when scikit-learn is unavailable.

    Args:
        config: Immutable :class:`MLModelConfig`; defaults to the standard
            TF-IDF + balanced logistic-regression configuration.

    Raises:
        TypeError: If ``config`` is neither ``None`` nor an
            :class:`MLModelConfig`.
    """

    __slots__ = ("_config", "_pipeline")

    def __init__(self, config: MLModelConfig | None = None) -> None:
        if config is None:
            config = MLModelConfig()
        if not isinstance(config, MLModelConfig):
            raise TypeError(
                "config must be an MLModelConfig or None, got "
                f"{type(config).__name__}"
            )
        self._config = config
        self._pipeline: Any | None = None

    @property
    def config(self) -> MLModelConfig:
        """The immutable model configuration used by this classifier."""
        return self._config

    @property
    def is_trained(self) -> bool:
        """Whether the classifier currently has a fitted model."""
        return self._pipeline is not None

    @property
    def pipeline(self) -> Any | None:
        """Fitted scikit-learn ``Pipeline`` or ``None`` if untrained.

        The pipeline is exposed for inspection; callers should treat it as
        read-only and use the classifier methods for normal operation.
        """
        return self._pipeline

    @property
    def classes(self) -> tuple[str, ...] | None:
        """Fitted class labels in model order, or ``None`` if untrained."""
        if self._pipeline is None:
            return None
        return tuple(str(label) for label in self._pipeline.classes_)

    def fit(
        self,
        training_data: Iterable[TrainingExample] | TrainingDataset,
        *,
        random_state: int | None = DEFAULT_RANDOM_STATE,
    ) -> MLClassifier:
        """Train the classifier from labelled failure descriptions.

        The input is validated, de-duplicated, and checked for class
        representation before a new pipeline is fitted. On validation or
        training failure the classifier keeps its previous state.

        Args:
            training_data: Validated dataset or iterable of
                :class:`TrainingExample` records.
            random_state: Seed passed to the classifier; defaults to ``42``.

        Returns:
            This classifier, now trained.

        Raises:
            TypeError: If ``training_data`` is not an iterable of examples.
            TrainingDataError: If the dataset is empty, malformed,
                contradictory, insufficiently represented, or cannot be
                fitted into a usable feature vocabulary.
            ModelConfigurationError: If ``random_state`` is invalid.
            MLDependencyError: If scikit-learn is not installed.
        """
        seed = validate_random_state(random_state)
        dataset = _coerce_training_dataset(training_data)
        pipeline = build_pipeline(self._config, random_state=seed)
        descriptions = [
            example.description for example in dataset.examples
        ]
        labels = [example.label for example in dataset.examples]
        try:
            pipeline.fit(descriptions, labels)
        except Exception as exc:
            raise TrainingDataError(
                f"failed to fit classifier on training data: {exc}"
            ) from exc
        self._pipeline = pipeline
        return self

    def fit_and_evaluate(
        self,
        training_data: Iterable[TrainingExample] | TrainingDataset,
        *,
        test_size: float = 0.25,
        random_state: int | None = DEFAULT_RANDOM_STATE,
    ) -> EvaluationResult:
        """Train on a stratified training split and evaluate on held-out data.

        The dataset is validated and split deterministically according to
        ``random_state``. The model is fitted only on the training portion and
        evaluated once on the held-out test portion; the returned metrics are
        never training-set accuracy. On success, this classifier retains the
        pipeline fitted on the training portion (it is not refitted on the
        full dataset).

        Args:
            training_data: Validated dataset or iterable of
                :class:`TrainingExample` records.
            test_size: Fraction reserved for held-out evaluation; must be
                strictly between 0 and 1. Defaults to ``0.25``.
            random_state: Seed for the stratified split and model
                initialization; defaults to ``42``.

        Returns:
            An :class:`EvaluationResult` with accuracy, macro and weighted
            precision/recall/F1, per-class metrics, and a confusion matrix.

        Raises:
            TypeError: If ``training_data`` is not an iterable of examples.
            TrainingDataError: If the dataset fails validation.
            ModelConfigurationError: If ``test_size`` or ``random_state`` is
                invalid.
            InsufficientEvaluationDataError: If the dataset is too small for
                a stratified train/test split with every label represented in
                both portions.
            MLDependencyError: If scikit-learn is not installed.
        """
        dataset = _coerce_training_dataset(training_data)
        split = split_training_data(
            dataset,
            test_size=test_size,
            random_state=random_state,
        )
        seed = validate_random_state(split.random_state)
        pipeline = build_pipeline(self._config, random_state=seed)

        train_descriptions = [
            example.description for example in split.train_examples
        ]
        train_labels = [
            example.label for example in split.train_examples
        ]
        try:
            pipeline.fit(train_descriptions, train_labels)
        except Exception as exc:
            raise TrainingDataError(
                f"failed to fit classifier on training data: {exc}"
            ) from exc

        test_descriptions = [
            example.description for example in split.test_examples
        ]
        test_labels = [
            example.label for example in split.test_examples
        ]
        predicted_labels = [
            str(label)
            for label in pipeline.predict(test_descriptions)
        ]
        result = _build_evaluation_result(
            test_labels,
            predicted_labels,
            labels=dataset.labels,
            train_size=split.train_size,
            test_size=split.test_size,
            random_state=seed,
        )
        self._pipeline = pipeline
        return result

    def predict(self, source: str | FailureRecord) -> PredictionResult:
        """Predict a failure category for one description or record.

        The input passes through the existing validation and preprocessing
        pipeline and then through the same feature extraction used in
        training. A trained classifier is required. Empty, malformed, or
        unsupported inputs raise the same validation/type exceptions as
        preprocessing.

        Args:
            source: Failure description string or :class:`FailureRecord`.

        Returns:
            An immutable :class:`PredictionResult` containing the original
            description, predicted category, all model class probabilities,
            and the derived ``confidence`` property (the probability assigned
            to the predicted category, not a real-world reliability guarantee).

        Raises:
            ModelNotTrainedError: If the classifier is untrained.
            TypeError: If ``source`` is neither a string nor a
                :class:`FailureRecord`.
            DescriptionValidationError: If the description fails validation.
            PredictionError: If the fitted model returns inconsistent output.
        """
        if self._pipeline is None:
            raise ModelNotTrainedError(
                "classifier is not trained; call fit(), fit_and_evaluate(), "
                "or load() before predict()"
            )
        preprocessing_result = preprocess(source)
        text = preprocessing_result.normalized_description

        try:
            raw_probabilities = self._pipeline.predict_proba([text])[0]
            predicted = self._pipeline.predict([text])[0]
            classes = tuple(
                str(label) for label in self._pipeline.classes_
            )
        except Exception as exc:
            raise PredictionError(
                f"model prediction failed: {exc}"
            ) from exc

        if len(classes) != len(raw_probabilities):
            raise PredictionError(
                "model returned inconsistent class probabilities"
            )
        category = str(predicted)
        if category not in classes:
            raise PredictionError(
                f"model predicted unknown category: {category!r}"
            )

        probabilities = tuple(
            sorted(
                (
                    ClassProbability(
                        label=label,
                        probability=float(value),
                    )
                    for label, value in zip(classes, raw_probabilities)
                ),
                key=lambda entry: (-entry.probability, entry.label),
            )
        )
        return PredictionResult(
            original_description=preprocessing_result.original_description,
            category=category,
            probabilities=probabilities,
        )

    def save(
        self,
        path: str | os.PathLike[str],
        *,
        overwrite: bool = False,
    ) -> Path:
        """Explicitly save the trained model artifact to ``path``.

        No default location exists and saving never happens automatically.
        Existing files are protected unless ``overwrite=True`` is passed.

        Args:
            path: Explicit destination file path.
            overwrite: Set ``True`` to deliberately replace an existing file.

        Returns:
            The path written.

        Raises:
            ModelNotTrainedError: If the classifier is untrained.
            TypeError: If ``path`` or ``overwrite`` has an invalid type.
            ModelSaveError: If writing is refused or fails.
        """
        if self._pipeline is None:
            raise ModelNotTrainedError(
                "classifier is not trained; fit or load a model before "
                "saving"
            )
        return save_artifact(
            path,
            config=self._config,
            pipeline=self._pipeline,
            overwrite=overwrite,
        )

    @classmethod
    def load(cls, path: str | os.PathLike[str]) -> MLClassifier:
        """Load a trusted local model artifact saved by :meth:`save`.

        Warning:
            Model artifacts use pickle internally. Only load files you created
            yourself or otherwise trust; never load untrusted artifacts.

        Args:
            path: Explicit path to a model artifact.

        Returns:
            A trained :class:`MLClassifier` restored from the artifact.

        Raises:
            TypeError: If ``path`` has an invalid type.
            MLDependencyError: If scikit-learn is not installed.
            ModelLoadError: If the artifact is missing, incompatible,
                corrupted, or invalid.
        """
        config, pipeline = load_artifact(path)
        classifier = cls(config)
        classifier._pipeline = pipeline
        return classifier
