"""Tests for explicit anomaly model persistence and artifact validation."""

from __future__ import annotations

import builtins
import pickle
from collections.abc import Callable
from pathlib import Path

import pytest

from fuckkit import (
    AnomalyDependencyError,
    AnomalyDetector,
    AnomalyLoadError,
    AnomalyModelConfig,
    AnomalyModelNotTrainedError,
    AnomalySaveError,
)

MAGIC = b"FUCKANOMALY\n"


def _fit_model(
    synthetic_anomaly_references: Callable[[], list[str]],
    config: AnomalyModelConfig | None = None,
) -> AnomalyDetector:
    return AnomalyDetector(
        config
        or AnomalyModelConfig(
            n_estimators=30,
            max_samples=6,
            contamination=0.1,
            random_state=11,
        )
    ).fit(synthetic_anomaly_references())


def _raw_artifact(payload: object, version: int | str = 2) -> bytes:
    header = MAGIC + f"{version}\n".encode("ascii")
    return header + pickle.dumps(payload)


def _extract_payload(artifact: Path) -> object:
    raw = artifact.read_bytes()
    header_end = raw.index(b"\n", len(MAGIC)) + 1
    return pickle.loads(raw[header_end:])


def test_save_load_roundtrip_preserves_predictions_and_configuration(
    synthetic_anomaly_references: Callable[[], list[str]],
    tmp_path: Path,
) -> None:
    pytest.importorskip("sklearn")
    model = _fit_model(synthetic_anomaly_references)
    assert list(tmp_path.iterdir()) == []
    target = tmp_path / "detector.fuckanomaly"

    saved_path = model.save(target)

    assert saved_path == target
    assert target.is_file()
    assert target.read_bytes().startswith(b"FUCKANOMALY\n2\n")
    assert list(tmp_path.iterdir()) == [target]

    loaded = AnomalyDetector.load(target)
    assert isinstance(loaded, AnomalyDetector)
    assert loaded is not model
    assert loaded.is_trained is True
    assert loaded.config == model.config
    assert loaded.reference_size == model.reference_size
    assert loaded.vocabulary_size == model.vocabulary_size
    assert loaded.score_threshold == model.score_threshold == 1.0
    assert loaded.isolation_threshold == model.isolation_threshold
    assert loaded.novelty_threshold == model.novelty_threshold
    assert loaded.algorithm == model.algorithm

    for text in (
        "HTTP 404 from catalog service while loading missing product",
        "ERR_CONNECTION_RESET while reading upstream response",
        "quantum flux capacitor exploded in kitchen sink",
    ):
        original = model.predict(text)
        restored = loaded.predict(text)
        assert restored == original
        assert restored.anomaly_score == original.anomaly_score
        assert restored.status is original.status

    second_target = tmp_path / "resaved.fuckanomaly"
    loaded.save(second_target)
    loaded_again = AnomalyDetector.load(second_target)
    assert loaded_again.predict(
        "ERR_CONNECTION_RESET while reading upstream response"
    ) == model.predict("ERR_CONNECTION_RESET while reading upstream response")


def test_save_refuses_overwrite_unless_explicit(
    synthetic_anomaly_references: Callable[[], list[str]],
    tmp_path: Path,
) -> None:
    pytest.importorskip("sklearn")
    model = _fit_model(synthetic_anomaly_references)
    target = tmp_path / "notes.fuckanomaly"
    target.write_text("unrelated precious content", encoding="utf-8")

    with pytest.raises(AnomalySaveError) as exc_info:
        model.save(target)

    assert "overwrite=True" in str(exc_info.value)
    assert target.read_text(encoding="utf-8") == "unrelated precious content"

    model.save(target, overwrite=True)
    assert target.read_bytes().startswith(b"FUCKANOMALY\n2\n")
    loaded = AnomalyDetector.load(target)
    assert loaded.config == model.config
    assert list(tmp_path.iterdir()) == [target]


def test_atomic_overwrite_failure_preserves_existing_file_and_cleans_temp(
    synthetic_anomaly_references: Callable[[], list[str]],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("sklearn")
    model = _fit_model(synthetic_anomaly_references)
    target = tmp_path / "precious.fuckanomaly"
    target.write_bytes(b"existing precious bytes")

    def fail_replace(source, destination):
        raise OSError("simulated atomic replace failure")

    monkeypatch.setattr(
        "fuckkit.anomaly.persistence.os.replace", fail_replace
    )

    with pytest.raises(AnomalySaveError):
        model.save(target, overwrite=True)

    assert target.read_bytes() == b"existing precious bytes"
    assert list(tmp_path.iterdir()) == [target]


def test_save_requires_trained_model_and_valid_paths(
    synthetic_anomaly_references: Callable[[], list[str]],
    tmp_path: Path,
) -> None:
    pytest.importorskip("sklearn")
    model = _fit_model(synthetic_anomaly_references)
    untrained = AnomalyDetector()

    with pytest.raises(AnomalyModelNotTrainedError):
        untrained.save(tmp_path / "untrained.fuckanomaly")
    with pytest.raises(TypeError):
        model.save(123)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        model.save(b"model.fuckanomaly")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        model.save(
            tmp_path / "model.fuckanomaly",
            overwrite="yes",  # type: ignore[arg-type]
        )
    with pytest.raises(AnomalySaveError):
        model.save("")
    with pytest.raises(AnomalySaveError):
        model.save("   ")
    with pytest.raises(AnomalySaveError):
        model.save(tmp_path)

    missing_parent = tmp_path / "missing" / "model.fuckanomaly"
    with pytest.raises(AnomalySaveError):
        model.save(missing_parent)
    assert not missing_parent.parent.exists()
    assert list(tmp_path.iterdir()) == []


def test_save_serialization_failure_leaves_no_file(
    synthetic_anomaly_references: Callable[[], list[str]],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("sklearn")
    model = _fit_model(synthetic_anomaly_references)
    target = tmp_path / "failure.fuckanomaly"

    def fail_dumps(*args, **kwargs):
        raise TypeError("simulated serialization failure")

    monkeypatch.setattr(
        "fuckkit.anomaly.persistence.pickle.dumps", fail_dumps
    )

    with pytest.raises(AnomalySaveError):
        model.save(target)

    assert not target.exists()
    assert list(tmp_path.iterdir()) == []


def test_save_and_load_validate_types_and_missing_files(
    tmp_path: Path,
) -> None:
    with pytest.raises(TypeError):
        AnomalyDetector.load(123)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        AnomalyDetector.load(b"model.fuckanomaly")  # type: ignore[arg-type]
    with pytest.raises(AnomalyLoadError):
        AnomalyDetector.load("")
    with pytest.raises(AnomalyLoadError):
        AnomalyDetector.load(tmp_path / "missing.fuckanomaly")
    with pytest.raises(AnomalyLoadError):
        AnomalyDetector.load(tmp_path)


def test_load_rejects_missing_or_corrupted_headers_and_payloads(
    tmp_path: Path,
) -> None:
    cases = {
        "empty.fuckanomaly": b"",
        "unrelated.fuckanomaly": b"not a fuck anomaly artifact",
        "legacy_ml.fuckanomaly": b"FUCKML\n1\n" + pickle.dumps({}),
        "legacy_v1.fuckanomaly": MAGIC + b"1\n" + pickle.dumps({}),
        "no_newline.fuckanomaly": MAGIC,
        "bad_version.fuckanomaly": MAGIC + b"not-an-int\npayload",
        "unsupported_version.fuckanomaly": (
            MAGIC + b"3\n" + pickle.dumps({})
        ),
        "empty_payload.fuckanomaly": MAGIC + b"2\n",
        "bad_pickle.fuckanomaly": MAGIC + b"2\nnot-a-pickle",
    }
    for name, content in cases.items():
        target = tmp_path / name
        target.write_bytes(content)
        with pytest.raises(AnomalyLoadError):
            AnomalyDetector.load(target)

    legacy_v1 = tmp_path / "legacy_v1.fuckanomaly"
    with pytest.raises(AnomalyLoadError, match="version 1"):
        AnomalyDetector.load(legacy_v1)
    legacy_v1_bad_payload = tmp_path / "legacy_v1_bad_payload.fuckanomaly"
    legacy_v1_bad_payload.write_bytes(MAGIC + b"1\nnot-a-pickle")
    with pytest.raises(AnomalyLoadError, match="version 1"):
        AnomalyDetector.load(legacy_v1_bad_payload)
    unsupported_v3 = tmp_path / "unsupported_version.fuckanomaly"
    with pytest.raises(AnomalyLoadError, match="version 3"):
        AnomalyDetector.load(unsupported_v3)


def test_load_rejects_invalid_configuration_payloads(
    synthetic_anomaly_references: Callable[[], list[str]],
    tmp_path: Path,
) -> None:
    pytest.importorskip("sklearn")
    model = _fit_model(synthetic_anomaly_references)
    artifact = tmp_path / "valid.fuckanomaly"
    model.save(artifact)
    payload_bytes = artifact.read_bytes()

    def payload_after_replace(mutator):
        payload = _extract_payload(artifact)
        mutator(payload)
        return _raw_artifact(payload)

    mutations = [
        lambda payload: payload.clear(),
        lambda payload: payload.__setitem__("format_version", 1),
        lambda payload: payload.__setitem__("format_version", 3),
        lambda payload: payload.__setitem__(
            "format_version", "2"
        ),
        lambda payload: payload.__setitem__("config", []),
        lambda payload: payload["config"].__setitem__("extra", 1),
        lambda payload: payload["config"].__setitem__(
            "contamination", 0.9
        ),
        lambda payload: payload["config"].__setitem__(
            "n_estimators", 0
        ),
        lambda payload: payload.__setitem__("extra", True),
        lambda payload: payload.__setitem__("state", []),
        lambda payload: payload["state"].__setitem__("extra", 1),
        lambda payload: payload["state"].__setitem__(
            "reference_size", 2
        ),
        lambda payload: payload["state"].__setitem__(
            "isolation_threshold", 0.0
        ),
        lambda payload: payload["state"].__setitem__(
            "novelty_threshold", -0.1
        ),
        lambda payload: payload["state"].__setitem__(
            "novelty_threshold", "bad"
        ),
        lambda payload: payload["state"].__setitem__(
            "centroid", "not-an-array"
        ),
    ]
    for index, mutate in enumerate(mutations):
        target = tmp_path / f"invalid_config_{index}.fuckanomaly"
        target.write_bytes(payload_after_replace(mutate))
        with pytest.raises(AnomalyLoadError):
            AnomalyDetector.load(target)

    assert payload_bytes.startswith(b"FUCKANOMALY\n2\n")


def test_load_rejects_invalid_fitted_state_payloads(
    synthetic_anomaly_references: Callable[[], list[str]],
    tmp_path: Path,
) -> None:
    pytest.importorskip("sklearn")
    model = _fit_model(synthetic_anomaly_references)
    artifact = tmp_path / "valid_state.fuckanomaly"
    model.save(artifact)

    def write_mutated(name: str, mutator) -> Path:
        payload = _extract_payload(artifact)
        mutator(payload)
        target = tmp_path / name
        target.write_bytes(_raw_artifact(payload))
        return target

    def wrong_vectorizer(payload):
        payload["state"]["vectorizer"] = object()

    def wrong_model(payload):
        payload["state"]["model"] = object()

    def invalid_centroid(payload):
        payload["state"]["centroid"] = payload["state"][
            "centroid"
        ] * 0.0

    def invalid_idf(payload):
        vectorizer = payload["state"]["vectorizer"]
        vectorizer.idf_ = vectorizer.idf_ * 0.0

    def invalid_model_features(payload):
        payload["state"]["model"].n_features_in_ = 99

    mutations = {
        "wrong_vectorizer.fuckanomaly": wrong_vectorizer,
        "wrong_model.fuckanomaly": wrong_model,
        "invalid_centroid.fuckanomaly": invalid_centroid,
        "invalid_idf.fuckanomaly": invalid_idf,
        "invalid_model_features.fuckanomaly": invalid_model_features,
    }
    for name, mutate in mutations.items():
        target = write_mutated(name, mutate)
        with pytest.raises(AnomalyLoadError):
            AnomalyDetector.load(target)


def test_load_reports_missing_optional_dependency(
    synthetic_anomaly_references: Callable[[], list[str]],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("sklearn")
    model = _fit_model(synthetic_anomaly_references)
    artifact = tmp_path / "dependency.fuckanomaly"
    model.save(artifact)
    real_import = builtins.__import__

    def blocked_import(
        name, globals=None, locals=None, fromlist=(), level=0
    ):
        if name == "sklearn" or name.startswith("sklearn."):
            raise ImportError("simulated missing scikit-learn")
        return real_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", blocked_import)
    with pytest.raises(AnomalyDependencyError) as exc_info:
        AnomalyDetector.load(artifact)
    assert ".[ml]" in str(exc_info.value)


def test_persistence_documents_trusted_local_warning_and_gitignore() -> None:
    assert "trusted" in (AnomalyDetector.load.__doc__ or "").lower()
    root = Path(__file__).resolve().parents[1]
    gitignore = (root / ".gitignore").read_text(encoding="utf-8")
    assert "*.fuckanomaly" in gitignore
