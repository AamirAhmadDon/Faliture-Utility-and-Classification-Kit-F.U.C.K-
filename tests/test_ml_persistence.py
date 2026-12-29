"""Tests for explicit ML model persistence and artifact validation."""

from __future__ import annotations

import builtins
import pickle
from collections.abc import Callable
from pathlib import Path

import pytest

from fuckkit import (
    MLClassifier,
    MLDependencyError,
    ModelLoadError,
    ModelNotTrainedError,
    ModelSaveError,
    TrainingExample,
)


def _fit_model(
    synthetic_training_examples: Callable[[], list[TrainingExample]],
) -> MLClassifier:
    return MLClassifier().fit(
        synthetic_training_examples(), random_state=42
    )


def _raw_artifact(payload: object, version: int = 1) -> bytes:
    header = b"FUCKML\n" + f"{version}\n".encode("ascii")
    return header + pickle.dumps(payload)


def _valid_config_payload() -> dict[str, object]:
    return {
        "C": 1.0,
        "max_features": None,
        "ngram_range": (1, 1),
        "class_weight": "balanced",
        "max_iter": 1000,
    }


def test_save_load_roundtrip_preserves_predictions_and_configuration(
    synthetic_training_examples: Callable[[], list[TrainingExample]],
    tmp_path: Path,
) -> None:
    pytest.importorskip("sklearn")
    model = _fit_model(synthetic_training_examples)
    target = tmp_path / "classifier.fuckml"

    saved_path = model.save(target)

    assert saved_path == target
    assert target.is_file()
    assert target.read_bytes().startswith(b"FUCKML\n1\n")

    loaded = MLClassifier.load(target)
    assert isinstance(loaded, MLClassifier)
    assert loaded is not model
    assert loaded.is_trained is True
    assert loaded.config == model.config
    assert loaded.classes == model.classes

    for text in (
        "SQLSTATE[08006] connection failed during migration",
        "operation timed out with timeout=5000ms",
        "NullPointerException in billing job",
    ):
        original = model.predict(text)
        restored = loaded.predict(text)
        assert restored.category == original.category
        assert restored.as_dict() == pytest.approx(original.as_dict())

    second_target = tmp_path / "resaved.fuckml"
    loaded.save(second_target)
    loaded_again = MLClassifier.load(second_target)
    assert loaded_again.classes == loaded.classes


def test_save_refuses_to_overwrite_unrelated_file_by_default(
    synthetic_training_examples: Callable[[], list[TrainingExample]],
    tmp_path: Path,
) -> None:
    pytest.importorskip("sklearn")
    model = _fit_model(synthetic_training_examples)
    target = tmp_path / "notes.fuckml"
    target.write_text("unrelated precious content", encoding="utf-8")

    with pytest.raises(ModelSaveError) as exc_info:
        model.save(target)

    assert "overwrite=True" in str(exc_info.value)
    assert target.read_text(encoding="utf-8") == "unrelated precious content"

    model.save(target, overwrite=True)
    assert target.read_bytes().startswith(b"FUCKML\n1\n")
    loaded = MLClassifier.load(target)
    assert loaded.classes == model.classes


def test_save_requires_trained_model_and_valid_paths(
    synthetic_training_examples: Callable[[], list[TrainingExample]],
    tmp_path: Path,
) -> None:
    pytest.importorskip("sklearn")
    model = _fit_model(synthetic_training_examples)
    untrained = MLClassifier()

    with pytest.raises(ModelNotTrainedError):
        untrained.save(tmp_path / "untrained.fuckml")
    with pytest.raises(TypeError):
        model.save(123)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        model.save(b"model.fuckml")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        model.save(
            tmp_path / "model.fuckml",
            overwrite="yes",  # type: ignore[arg-type]
        )
    with pytest.raises(ModelSaveError):
        model.save("")
    with pytest.raises(ModelSaveError):
        model.save(tmp_path)

    missing_parent = tmp_path / "missing" / "model.fuckml"
    with pytest.raises(ModelSaveError):
        model.save(missing_parent)
    assert not missing_parent.parent.exists()


def test_save_pickle_failure_reports_error_and_leaves_no_file(
    synthetic_training_examples: Callable[[], list[TrainingExample]],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("sklearn")
    model = _fit_model(synthetic_training_examples)
    target = tmp_path / "failure.fuckml"

    def fail_dumps(*args, **kwargs):
        raise TypeError("simulated serialization failure")

    monkeypatch.setattr(
        "fuckkit.ml.persistence.pickle.dumps", fail_dumps
    )

    with pytest.raises(ModelSaveError):
        model.save(target)

    assert not target.exists()
    assert list(tmp_path.iterdir()) == []


def test_overwrite_failure_keeps_existing_artifact_and_cleans_temp(
    synthetic_training_examples: Callable[[], list[TrainingExample]],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("sklearn")
    model = _fit_model(synthetic_training_examples)
    target = tmp_path / "existing.fuckml"
    model.save(target)
    original_bytes = target.read_bytes()

    def fail_replace(source, destination):
        raise OSError("simulated replace failure")

    monkeypatch.setattr("fuckkit.ml.persistence.os.replace", fail_replace)

    with pytest.raises(ModelSaveError):
        model.save(target, overwrite=True)

    assert target.read_bytes() == original_bytes
    assert [entry.name for entry in tmp_path.iterdir()] == [
        "existing.fuckml"
    ]


@pytest.mark.parametrize(
    "raw_contents",
    [
        b"unrelated file",
        pickle.dumps({"format_version": 1}),
        b"FUCKML\n",
        b"FUCKML\nnot-a-version\npayload",
        b"FUCKML\n999\npayload",
        b"FUCKML\n1\n",
        b"FUCKML\n1\nnot a valid pickle payload",
        _raw_artifact(["not", "a", "dict"]),
        _raw_artifact(
            {"format_version": 999, "config": {}, "pipeline": None}
        ),
        _raw_artifact(
            {
                "format_version": 1,
                "config": {"C": 1.0},
                "pipeline": None,
            }
        ),
        _raw_artifact(
            {
                "format_version": 1,
                "config": _valid_config_payload(),
                "pipeline": None,
            }
        ),
        _raw_artifact(
            {
                "format_version": 1,
                "config": {
                    "C": 0.0,
                    "max_features": None,
                    "ngram_range": (1, 1),
                    "class_weight": "balanced",
                    "max_iter": 1000,
                },
                "pipeline": None,
            }
        ),
    ],
)
def test_load_rejects_missing_malformed_or_invalid_artifacts(
    raw_contents: bytes,
    tmp_path: Path,
) -> None:
    pytest.importorskip("sklearn")
    target = tmp_path / "bad.fuckml"
    target.write_bytes(raw_contents)

    with pytest.raises(ModelLoadError):
        MLClassifier.load(target)


def test_load_rejects_missing_directory_and_invalid_path_types(
    tmp_path: Path,
) -> None:
    with pytest.raises(ModelLoadError):
        MLClassifier.load(tmp_path / "missing.fuckml")
    with pytest.raises(ModelLoadError):
        MLClassifier.load(tmp_path)
    with pytest.raises(ModelLoadError):
        MLClassifier.load("")
    with pytest.raises(TypeError):
        MLClassifier.load(123)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        MLClassifier.load(b"model.fuckml")  # type: ignore[arg-type]


def test_load_requires_optional_sklearn_dependency(
    synthetic_training_examples: Callable[[], list[TrainingExample]],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("sklearn")
    model = _fit_model(synthetic_training_examples)
    target = tmp_path / "dependency.fuckml"
    model.save(target)

    real_import = builtins.__import__

    def blocked_import(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "sklearn" or name.startswith("sklearn."):
            raise ImportError("simulated missing scikit-learn")
        return real_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", blocked_import)

    with pytest.raises(MLDependencyError) as exc_info:
        MLClassifier.load(target)
    assert ".[ml]" in str(exc_info.value)


def test_training_evaluation_and_prediction_never_auto_save(
    synthetic_training_examples: Callable[[], list[TrainingExample]],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("sklearn")
    monkeypatch.chdir(tmp_path)
    examples = synthetic_training_examples()
    model = MLClassifier()

    evaluation = model.fit_and_evaluate(
        examples, test_size=0.25, random_state=42
    )
    prediction = model.predict("request timeout after 5000ms")

    assert evaluation.test_size == 6
    assert prediction.category in model.classes
    assert list(tmp_path.iterdir()) == []

    model.save(tmp_path / "explicit.fuckml")
    assert [entry.name for entry in tmp_path.iterdir()] == [
        "explicit.fuckml"
    ]
