"""Explicit save/load persistence for trained anomaly detector artifacts.

Artifacts use a small versioned header followed by a pickled payload
containing the validated configuration and fitted profile components.
Because pickle can execute arbitrary code during loading, artifacts must come
only from a trusted local source; never load model files from untrusted
origins. Nothing here saves automatically, and callers must supply an
explicit path.
"""

from __future__ import annotations

import math
import os
import pickle
import tempfile
from pathlib import Path
from typing import Any

from .config import AnomalyModelConfig
from .data import MIN_REFERENCE_DESCRIPTIONS
from .dependencies import require_anomaly_dependencies
from .errors import (
    AnomalyConfigurationError,
    AnomalyLoadError,
    AnomalySaveError,
)
from .features import FEATURE_COUNT
from .state import FittedState

__all__ = ["load_artifact", "save_artifact"]

_ARTIFACT_MAGIC = b"FUCKANOMALY\n"
_ARTIFACT_FORMAT_VERSION = 2
_CONFIG_KEYS = frozenset(
    {"n_estimators", "max_samples", "contamination", "random_state"}
)
_PAYLOAD_KEYS = frozenset({"format_version", "config", "state"})
_STATE_KEYS = frozenset(
    {
        "vectorizer",
        "model",
        "centroid",
        "reference_size",
        "isolation_threshold",
        "novelty_threshold",
    }
)


def _coerce_path(path: object, *, error_type: type[Exception]) -> Path:
    if isinstance(path, bytes) or not isinstance(path, (str, os.PathLike)):
        raise TypeError(
            "path must be a str or os.PathLike[str], got "
            f"{type(path).__name__}"
        )
    raw = os.fspath(path)
    if not isinstance(raw, str):
        raise TypeError(
            "path must be a str or os.PathLike[str], got bytes path"
        )
    if not raw.strip():
        raise error_type("anomaly model path must not be empty")
    return Path(raw)


def _config_to_payload(config: AnomalyModelConfig) -> dict[str, Any]:
    return {
        "n_estimators": config.n_estimators,
        "max_samples": config.max_samples,
        "contamination": config.contamination,
        "random_state": config.random_state,
    }


def save_artifact(
    path: str | os.PathLike[str],
    *,
    config: AnomalyModelConfig,
    state: FittedState,
    overwrite: bool = False,
) -> Path:
    """Write a trained anomaly model artifact to an explicit path.

    By default an existing file is never overwritten. The parent directory
    must already exist and is never created automatically. When overwriting
    is explicitly enabled, data is written to a temporary file in the same
    directory and atomically moved into place.

    Args:
        path: Explicit destination file path.
        config: Configuration used to fit the detector.
        state: Fitted detector profile components to persist.
        overwrite: If ``True``, deliberately replace an existing file.

    Returns:
        The destination path that was written.

    Raises:
        TypeError: If ``path`` or ``overwrite`` has an invalid type.
        AnomalySaveError: If the path is unusable, exists and overwrite was
            not requested, or writing fails.
    """
    if not isinstance(overwrite, bool):
        raise TypeError(
            f"overwrite must be a bool, got {type(overwrite).__name__}"
        )
    target = _coerce_path(path, error_type=AnomalySaveError)

    try:
        exists = target.exists()
        is_directory = target.is_dir() if exists else False
        parent = target.parent
        parent_ok = parent.exists() and parent.is_dir()
    except OSError as exc:
        raise AnomalySaveError(
            f"cannot inspect anomaly artifact path {target}: {exc}"
        ) from exc

    if is_directory:
        raise AnomalySaveError(
            f"anomaly model path is a directory: {target}"
        )
    if exists and not overwrite:
        raise AnomalySaveError(
            f"refusing to overwrite existing file {target}; pass "
            "overwrite=True to replace it deliberately"
        )
    if not parent_ok:
        raise AnomalySaveError(
            "anomaly artifact parent directory does not exist: "
            f"{parent}"
        )

    payload = {
        "format_version": _ARTIFACT_FORMAT_VERSION,
        "config": _config_to_payload(config),
        "state": {
            "vectorizer": state.vectorizer,
            "model": state.model,
            "centroid": state.centroid,
            "reference_size": state.reference_size,
            "isolation_threshold": state.isolation_threshold,
            "novelty_threshold": state.novelty_threshold,
        },
    }
    try:
        serialized = pickle.dumps(
            payload, protocol=pickle.HIGHEST_PROTOCOL
        )
    except Exception as exc:
        raise AnomalySaveError(
            f"failed to serialize anomaly model artifact: {exc}"
        ) from exc

    header = (
        _ARTIFACT_MAGIC
        + f"{_ARTIFACT_FORMAT_VERSION}\n".encode("ascii")
    )
    contents = header + serialized

    if not overwrite:
        try:
            with target.open("xb") as handle:
                handle.write(contents)
                handle.flush()
                os.fsync(handle.fileno())
        except FileExistsError as exc:
            raise AnomalySaveError(
                f"refusing to overwrite existing file {target}; pass "
                "overwrite=True to replace it deliberately"
            ) from exc
        except OSError as exc:
            try:
                target.unlink(missing_ok=True)
            except OSError:
                pass
            raise AnomalySaveError(
                f"failed to write anomaly model artifact {target}: {exc}"
            ) from exc
        return target

    temp_path: Path | None = None
    try:
        descriptor, temp_name = tempfile.mkstemp(
            prefix=f".{target.name}.",
            suffix=".tmp",
            dir=str(target.parent),
        )
        temp_path = Path(temp_name)
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(contents)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_path, target)
        temp_path = None
    except OSError as exc:
        raise AnomalySaveError(
            f"failed to write anomaly model artifact {target}: {exc}"
        ) from exc
    finally:
        if temp_path is not None:
            try:
                temp_path.unlink(missing_ok=True)
            except OSError:
                pass
    return target


def _validate_vocabulary(vectorizer: Any) -> dict[str, int]:
    try:
        vocabulary = vectorizer.vocabulary_
    except Exception as exc:
        raise AnomalyLoadError(
            "invalid anomaly artifact vectorizer: missing vocabulary"
        ) from exc
    if not isinstance(vocabulary, dict) or not vocabulary:
        raise AnomalyLoadError(
            "invalid anomaly artifact vectorizer: malformed vocabulary"
        )
    if not all(
        isinstance(token, str)
        and token
        and isinstance(index, int)
        and not isinstance(index, bool)
        and 0 <= index < len(vocabulary)
        for token, index in vocabulary.items()
    ):
        raise AnomalyLoadError(
            "invalid anomaly artifact vectorizer: invalid vocabulary entries"
        )
    if len(set(vocabulary.values())) != len(vocabulary):
        raise AnomalyLoadError(
            "invalid anomaly artifact vectorizer: duplicate vocabulary "
            "indices"
        )
    return vocabulary


def load_artifact(
    path: str | os.PathLike[str],
) -> tuple[AnomalyModelConfig, FittedState]:
    """Load and validate an anomaly artifact saved by FUCK.

    The header and format version are validated before the pickled payload
    is deserialized. The loaded payload must contain a supported
    configuration and structurally valid fitted profile components.

    Args:
        path: Explicit path to a trusted local anomaly model artifact.

    Returns:
        A ``(config, state)`` tuple.

    Raises:
        TypeError: If ``path`` has an invalid type.
        AnomalyDependencyError: If scikit-learn is unavailable.
        AnomalyLoadError: If the file is missing, not a FUCK anomaly
            artifact, has an unsupported format, is corrupted, or contains
            invalid configuration or profile data.
    """
    target = _coerce_path(path, error_type=AnomalyLoadError)
    try:
        if not target.exists():
            raise AnomalyLoadError(
                f"anomaly model file does not exist: {target}"
            )
        if target.is_dir():
            raise AnomalyLoadError(
                f"anomaly model path is a directory: {target}"
            )
        raw = target.read_bytes()
    except AnomalyLoadError:
        raise
    except OSError as exc:
        raise AnomalyLoadError(
            f"failed to read anomaly artifact {target}: {exc}"
        ) from exc

    if not raw.startswith(_ARTIFACT_MAGIC):
        raise AnomalyLoadError(
            f"{target} is not a FUCK anomaly model artifact "
            "(missing format header)"
        )
    remainder = raw[len(_ARTIFACT_MAGIC):]
    newline_index = remainder.find(b"\n")
    if newline_index == -1:
        raise AnomalyLoadError(
            f"truncated anomaly artifact header in {target}"
        )
    try:
        version = int(
            remainder[:newline_index].decode("ascii")
        )
    except (UnicodeDecodeError, ValueError) as exc:
        raise AnomalyLoadError(
            f"invalid anomaly artifact format version in {target}"
        ) from exc
    if version != _ARTIFACT_FORMAT_VERSION:
        if version == 1:
            raise AnomalyLoadError(
                "unsupported FUCK anomaly artifact format version 1; "
                "version-1 artifacts are incompatible with "
                f"format version {_ARTIFACT_FORMAT_VERSION}"
            )
        raise AnomalyLoadError(
            f"unsupported FUCK anomaly artifact format version {version}; "
            f"this version supports {_ARTIFACT_FORMAT_VERSION}"
        )
    payload_bytes = remainder[newline_index + 1:]
    if not payload_bytes:
        raise AnomalyLoadError(
            f"truncated anomaly artifact payload in {target}"
        )

    backend = require_anomaly_dependencies()
    try:
        payload = pickle.loads(payload_bytes)
    except Exception as exc:
        raise AnomalyLoadError(
            f"failed to deserialize anomaly artifact {target}: {exc}"
        ) from exc

    if not isinstance(payload, dict) or set(payload) != _PAYLOAD_KEYS:
        raise AnomalyLoadError(
            "invalid anomaly artifact payload: expected a mapping with "
            "format_version, config, and state"
        )
    if payload.get("format_version") != _ARTIFACT_FORMAT_VERSION:
        raise AnomalyLoadError(
            "invalid or unsupported anomaly artifact format version in "
            "payload"
        )
    config_data = payload.get("config")
    if not isinstance(config_data, dict) or set(config_data) != _CONFIG_KEYS:
        raise AnomalyLoadError(
            "invalid anomaly artifact payload: malformed configuration"
        )
    try:
        config = AnomalyModelConfig(**config_data)
    except (TypeError, AnomalyConfigurationError) as exc:
        raise AnomalyLoadError(
            f"invalid anomaly model configuration in artifact: {exc}"
        ) from exc

    state_data = payload.get("state")
    if not isinstance(state_data, dict) or set(state_data) != _STATE_KEYS:
        raise AnomalyLoadError(
            "invalid anomaly artifact payload: malformed fitted state"
        )
    vectorizer = state_data.get("vectorizer")
    if not isinstance(vectorizer, backend.TfidfVectorizer) or not callable(
        getattr(vectorizer, "transform", None)
    ):
        raise AnomalyLoadError(
            "invalid anomaly artifact payload: expected a fitted TF-IDF "
            "vectorizer"
        )
    vocabulary = _validate_vocabulary(vectorizer)
    try:
        idf_values = vectorizer.idf_
        valid_idf = (
            len(idf_values) == len(vocabulary)
            and bool(
                backend.numpy.all(
                    backend.numpy.isfinite(idf_values)
                )
            )
            and bool(backend.numpy.all(idf_values > 0))
        )
    except Exception:
        valid_idf = False
    if not valid_idf:
        raise AnomalyLoadError(
            "invalid anomaly artifact vectorizer: missing fitted TF-IDF "
            "weights"
        )

    model = state_data.get("model")
    if not isinstance(model, backend.IsolationForest) or not callable(
        getattr(model, "score_samples", None)
    ):
        raise AnomalyLoadError(
            "invalid anomaly artifact payload: expected a fitted "
            "isolation-forest model"
        )
    try:
        estimators = model.estimators_
        offset = float(model.offset_)
    except Exception as exc:
        raise AnomalyLoadError(
            "invalid anomaly artifact model: missing fitted attributes"
        ) from exc
    if not estimators or len(estimators) == 0:
        raise AnomalyLoadError(
            "invalid anomaly artifact model: no fitted estimators"
        )
    if not math.isfinite(offset):
        raise AnomalyLoadError(
            "invalid anomaly artifact model: non-finite threshold"
        )
    if getattr(model, "n_features_in_", None) != FEATURE_COUNT:
        raise AnomalyLoadError(
            "invalid anomaly artifact model: unexpected feature count"
        )

    reference_size = state_data.get("reference_size")
    if (
        isinstance(reference_size, bool)
        or not isinstance(reference_size, int)
        or reference_size < MIN_REFERENCE_DESCRIPTIONS
    ):
        raise AnomalyLoadError(
            "invalid anomaly artifact payload: invalid reference size"
        )

    threshold_values: dict[str, float] = {}
    for field_name in ("isolation_threshold", "novelty_threshold"):
        raw_threshold = state_data.get(field_name)
        if isinstance(raw_threshold, bool) or not isinstance(
            raw_threshold, (int, float)
        ):
            raise AnomalyLoadError(
                f"invalid anomaly artifact payload: {field_name} must be "
                "a number"
            )
        numeric_threshold = float(raw_threshold)
        if (
            not math.isfinite(numeric_threshold)
            or numeric_threshold <= 0.0
        ):
            raise AnomalyLoadError(
                f"invalid anomaly artifact payload: {field_name} must be "
                "finite and positive"
            )
        threshold_values[field_name] = numeric_threshold

    np = backend.numpy
    raw_centroid = state_data.get("centroid")
    if not isinstance(raw_centroid, np.ndarray):
        raise AnomalyLoadError(
            "invalid anomaly artifact payload: centroid is not a numeric "
            "array"
        )
    try:
        centroid = np.asarray(raw_centroid, dtype=float)
    except (TypeError, ValueError) as exc:
        raise AnomalyLoadError(
            "invalid anomaly artifact payload: centroid contains invalid "
            "values"
        ) from exc
    if centroid.shape != (len(vocabulary),) or not bool(
        np.all(np.isfinite(centroid))
    ):
        raise AnomalyLoadError(
            "invalid anomaly artifact payload: centroid shape or values "
            "are invalid"
        )
    centroid_norm = float(np.linalg.norm(centroid))
    if not math.isfinite(centroid_norm) or abs(centroid_norm - 1.0) > 1e-6:
        raise AnomalyLoadError(
            "invalid anomaly artifact payload: centroid is not normalized"
        )
    state = FittedState(
        vectorizer=vectorizer,
        model=model,
        centroid=centroid,
        vocabulary=frozenset(vocabulary),
        isolation_threshold=threshold_values["isolation_threshold"],
        novelty_threshold=threshold_values["novelty_threshold"],
        reference_size=reference_size,
    )
    return config, state
