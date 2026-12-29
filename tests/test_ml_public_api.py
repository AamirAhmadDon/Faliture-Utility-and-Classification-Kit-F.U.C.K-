"""Tests for ML public API exposure, optional dependency, and integration."""

from __future__ import annotations

import builtins
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

import pytest

import fuckkit
import fuckkit.ml as ml
from fuckkit import (
    DEFAULT_RULES,
    MLClassifier,
    MLDependencyError,
    MLModelConfig,
    RuleEngine,
    TrainingExample,
    ClassificationStatus,
    FailureRecord,
    prepare_training_data,
    preprocess,
    split_training_data,
)

EXISTING_PUBLIC_NAMES = {
    "DEFAULT_RULES",
    "DEFAULT_STOPWORDS",
    "MAX_DESCRIPTION_LENGTH",
    "ClassificationResult",
    "ClassificationRule",
    "ClassificationStatus",
    "DescriptionTooLongError",
    "DescriptionValidationError",
    "EmptyDescriptionError",
    "FailureCategory",
    "FailureRecord",
    "NonAlphanumericDescriptionError",
    "PreprocessingResult",
    "RuleEngine",
    "RuleMatch",
    "__version__",
    "extract_keywords",
    "normalize_description",
    "preprocess",
    "tokenize",
    "validate_description",
}


def _minimal_examples() -> list[TrainingExample]:
    return [
        TrainingExample.from_description(
            "connection refused", "network_connectivity"
        ),
        TrainingExample.from_description(
            "socket reset", "network_connectivity"
        ),
        TrainingExample.from_description("request timeout", "timeout"),
        TrainingExample.from_description("deadline exceeded", "timeout"),
    ]


def test_public_imports_preserve_existing_and_expose_ml_api() -> None:
    assert fuckkit.__version__ == "0.1.0"
    assert len(fuckkit.__all__) == len(set(fuckkit.__all__))
    assert EXISTING_PUBLIC_NAMES <= set(fuckkit.__all__)
    assert set(ml.__all__) <= set(fuckkit.__all__)
    assert len(ml.__all__) == len(set(ml.__all__))

    for name in fuckkit.__all__:
        assert hasattr(fuckkit, name), f"missing top-level export: {name}"
    for name in ml.__all__:
        assert hasattr(ml, name), f"missing ml export: {name}"
        assert getattr(fuckkit, name) is getattr(ml, name)


def test_importing_fuckkit_does_not_import_sklearn() -> None:
    script = (
        "import sys\n"
        "import fuckkit\n"
        "assert 'sklearn' not in sys.modules\n"
        "assert fuckkit.MLClassifier().pipeline is None\n"
        "from fuckkit import (\n"
        "    MLClassifier, MLModelConfig, TrainingExample,\n"
        "    extract_feature_tokens, prepare_training_data,\n"
        ")\n"
        "assert 'sklearn' not in sys.modules\n"
        "MLClassifier()\n"
        "MLModelConfig()\n"
        "extract_feature_tokens('HTTP 404 on 10.0.0.1')\n"
        "prepare_training_data([\n"
        "    TrainingExample.from_description(\n"
        "        'connection refused', 'network_connectivity'\n"
        "    ),\n"
        "    TrainingExample.from_description(\n"
        "        'socket reset', 'network_connectivity'\n"
        "    ),\n"
        "    TrainingExample.from_description(\n"
        "        'request timeout', 'timeout'\n"
        "    ),\n"
        "    TrainingExample.from_description(\n"
        "        'deadline exceeded', 'timeout'\n"
        "    ),\n"
        "])\n"
        "assert 'sklearn' not in sys.modules\n"
        "print('ok')\n"
    )
    completed = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    assert completed.stdout.strip() == "ok"


def test_existing_rule_engine_and_preprocessing_behavior_unchanged() -> None:
    engine = RuleEngine(DEFAULT_RULES)
    matched = engine.evaluate(preprocess("Database connection refused"))

    assert matched.status is ClassificationStatus.MATCHED
    assert matched.category == "database_connectivity"
    assert matched.matched_rule_id == "database-connection-refused"
    assert matched.selection_reason == (
        "Selected 'database-connection-refused': higher priority than 1 "
        "other matching rule (80 > 60)."
    )
    assert matched.observed_tokens == (
        "Database",
        "connection",
        "refused",
    )
    assert RuleEngine().evaluate(preprocess("timeout")).status is (
        ClassificationStatus.UNMATCHED
    )
    assert preprocess("HTTP 404 on 10.0.0.1").keywords == (
        "HTTP",
        "404",
        "10.0.0.1",
    )


def test_missing_sklearn_dependency_raises_explicit_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    examples = _minimal_examples()
    dataset = prepare_training_data(examples)
    real_import = builtins.__import__

    def blocked_import(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "sklearn" or name.startswith("sklearn."):
            raise ImportError("simulated missing scikit-learn")
        return real_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", blocked_import)

    # Non-ML-dependent configuration and preparation still work.
    assert MLModelConfig().class_weight == "balanced"

    with pytest.raises(MLDependencyError) as fit_exc:
        MLClassifier().fit(dataset)
    assert ".[ml]" in str(fit_exc.value)

    with pytest.raises(MLDependencyError):
        split_training_data(dataset, test_size=0.5, random_state=42)

    with pytest.raises(MLDependencyError):
        MLClassifier().fit_and_evaluate(
            dataset, test_size=0.5, random_state=42
        )


def test_end_to_end_training_evaluation_prediction_and_persistence(
    synthetic_training_examples: Callable[[], list[TrainingExample]],
    tmp_path: Path,
) -> None:
    pytest.importorskip("sklearn")
    dataset = prepare_training_data(synthetic_training_examples())
    model = MLClassifier()

    evaluation = model.fit_and_evaluate(
        dataset, test_size=0.25, random_state=42
    )
    assert evaluation.train_size + evaluation.test_size == dataset.size
    assert evaluation.test_size == 6
    assert evaluation.labels == dataset.labels

    unseen = "SQLSTATE[08006] connection failed after migration"
    prediction = model.predict(unseen)
    assert prediction.original_description == unseen
    assert prediction.category == "database_connectivity"
    assert prediction.confidence == pytest.approx(
        max(entry.probability for entry in prediction.probabilities)
    )

    record = FailureRecord.from_description(
        "  request hit timeout=5000ms waiting  "
    )
    record_prediction = model.predict(record)
    assert record_prediction.category == "timeout"
    assert record_prediction.original_description == (
        record.original_description
    )

    artifact = tmp_path / "workflow.fuckml"
    model.save(artifact)
    restored = MLClassifier.load(artifact)
    restored_prediction = restored.predict(unseen)
    assert restored_prediction.category == prediction.category
    assert restored_prediction.as_dict() == pytest.approx(
        prediction.as_dict()
    )

    rule_result = RuleEngine(DEFAULT_RULES).evaluate(
        preprocess("Database connection refused")
    )
    assert rule_result.category == "database_connectivity"
