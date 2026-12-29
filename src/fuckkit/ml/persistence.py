"""Explicit save/load persistence for trained ML classifier artifacts.

Artifacts use a small versioned header followed by a pickled payload
containing the model configuration and a fitted scikit-learn ``Pipeline``.
Because pickle can execute arbitrary code during loading, artifacts must come
only from a trusted local source; never load model files from untrusted
origins. Nothing in this module saves automatically, and callers must supply
an explicit path.
"""

from __future__ import annotations

import os
import pickle
import tempfile
from pathlib import Path
from typing import Any

from .config import MLModelConfig
from .data import SUPPORTED_LABELS
from .dependencies import require_ml_dependencies
from .errors import (
    ModelConfigurationError,
    ModelLoadError,
    ModelSaveError,
)

__all__ = ["load_artifact", "save_artifact"]

_ARTIFACT_MAGIC = b"FUCKML\n"
_ARTIFACT_FORMAT_VERSION = 1
_SUPPORTED_LABEL_SET = frozenset(SUPPORTED_LABELS)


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
        raise error_type("model path must not be empty")
    return Path(raw)


def _config_to_payload(config: MLModelConfig) -> dict[str, Any]:
    return {
        "C": config.C,
        "max_features": config.max_features,
        "ngram_range": config.ngram_range,
        "class_weight": config.class_weight,
        "max_iter": config.max_iter,
    }


def save_artifact(
    path: str | os.PathLike[str],
    *,
    config: MLModelConfig,
    pipeline: Any,
    overwrite: bool = False,
) -> Path:
    """Write a trained model artifact to an explicit filesystem path.

    By default an existing file is never overwritten. The parent directory
    must already exist and is never created automatically. When overwriting
    is explicitly enabled, data is written to a temporary file in the same
    directory and atomically moved into place.

    Args:
        path: Explicit destination file path.
        config: Configuration used to train the pipeline.
        pipeline: Fitted scikit-learn pipeline to persist.
        overwrite: If ``True``, deliberately replace an existing file.

    Returns:
        The destination path that was written.

    Raises:
        TypeError: If ``path`` or ``overwrite`` has an invalid type.
        ModelSaveError: If the path is unusable, exists and overwrite was
            not requested, or writing fails.
    """
    if not isinstance(overwrite, bool):
        raise TypeError(
            f"overwrite must be a bool, got {type(overwrite).__name__}"
        )
    target = _coerce_path(path, error_type=ModelSaveError)

    try:
        exists = target.exists()
        is_directory = target.is_dir() if exists else False
        parent = target.parent
        parent_ok = parent.exists() and parent.is_dir()
    except OSError as exc:
        raise ModelSaveError(
            f"cannot inspect model artifact path {target}: {exc}"
        ) from exc

    if is_directory:
        raise ModelSaveError(f"model path is a directory: {target}")
    if exists and not overwrite:
        raise ModelSaveError(
            f"refusing to overwrite existing file {target}; pass "
            "overwrite=True to replace it deliberately"
        )
    if not parent_ok:
        raise ModelSaveError(
            f"model artifact parent directory does not exist: {parent}"
        )

    payload = {
        "format_version": _ARTIFACT_FORMAT_VERSION,
        "config": _config_to_payload(config),
        "pipeline": pipeline,
    }
    try:
        serialized = pickle.dumps(
            payload, protocol=pickle.HIGHEST_PROTOCOL
        )
    except Exception as exc:
        raise ModelSaveError(
            f"failed to serialize model artifact: {exc}"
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
            raise ModelSaveError(
                f"refusing to overwrite existing file {target}; pass "
                "overwrite=True to replace it deliberately"
            ) from exc
        except OSError as exc:
            try:
                target.unlink(missing_ok=True)
            except OSError:
                pass
            raise ModelSaveError(
                f"failed to write model artifact {target}: {exc}"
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
        raise ModelSaveError(
            f"failed to write model artifact {target}: {exc}"
        ) from exc
    finally:
        if temp_path is not None:
            try:
                temp_path.unlink(missing_ok=True)
            except OSError:
                pass
    return target


def load_artifact(
    path: str | os.PathLike[str],
) -> tuple[MLModelConfig, Any]:
    """Load and validate a model artifact saved by FUCK.

    The artifact header and format version are validated before the pickled
    payload is deserialized. The loaded payload must contain a supported
    configuration and a fitted scikit-learn ``Pipeline`` whose classes are a
    subset of :class:`fuckkit.default_rules.FailureCategory`.

    Args:
        path: Explicit path to a trusted local model artifact.

    Returns:
        A ``(config, pipeline)`` tuple.

    Raises:
        TypeError: If ``path`` has an invalid type.
        MLDependencyError: If scikit-learn is unavailable.
        ModelLoadError: If the file is missing, not a FUCK model artifact,
            has an unsupported format, is corrupted, or contains invalid
            configuration/pipeline data.
    """
    target = _coerce_path(path, error_type=ModelLoadError)
    try:
        if not target.exists():
            raise ModelLoadError(f"model file does not exist: {target}")
        if target.is_dir():
            raise ModelLoadError(f"model path is a directory: {target}")
        raw = target.read_bytes()
    except ModelLoadError:
        raise
    except OSError as exc:
        raise ModelLoadError(
            f"failed to read model artifact {target}: {exc}"
        ) from exc

    if not raw.startswith(_ARTIFACT_MAGIC):
        raise ModelLoadError(
            f"{target} is not a FUCK ML model artifact "
            "(missing format header)"
        )
    remainder = raw[len(_ARTIFACT_MAGIC):]
    newline_index = remainder.find(b"\n")
    if newline_index == -1:
        raise ModelLoadError(
            f"truncated model artifact header in {target}"
        )
    try:
        version = int(remainder[:newline_index].decode("ascii"))
    except (UnicodeDecodeError, ValueError) as exc:
        raise ModelLoadError(
            f"invalid model artifact format version in {target}"
        ) from exc
    if version != _ARTIFACT_FORMAT_VERSION:
        raise ModelLoadError(
            f"unsupported FUCK ML artifact format version {version}; "
            f"this version supports {_ARTIFACT_FORMAT_VERSION}"
        )
    payload_bytes = remainder[newline_index + 1:]
    if not payload_bytes:
        raise ModelLoadError(
            f"truncated model artifact payload in {target}"
        )

    backend = require_ml_dependencies()
    try:
        payload = pickle.loads(payload_bytes)
    except Exception as exc:
        raise ModelLoadError(
            f"failed to deserialize model artifact {target}: {exc}"
        ) from exc

    if not isinstance(payload, dict):
        raise ModelLoadError(
            "invalid model artifact payload: expected a mapping"
        )
    if payload.get("format_version") != _ARTIFACT_FORMAT_VERSION:
        raise ModelLoadError(
            "invalid or unsupported model artifact format version in payload"
        )
    config_data = payload.get("config")
    expected_config_keys = {
        "C",
        "max_features",
        "ngram_range",
        "class_weight",
        "max_iter",
    }
    if (
        not isinstance(config_data, dict)
        or set(config_data) != expected_config_keys
    ):
        raise ModelLoadError(
            "invalid model artifact payload: malformed configuration"
        )
    try:
        config = MLModelConfig(**config_data)
    except (TypeError, ModelConfigurationError) as exc:
        raise ModelLoadError(
            f"invalid model configuration in artifact: {exc}"
        ) from exc

    pipeline = payload.get("pipeline")
    if not isinstance(pipeline, backend.Pipeline):
        raise ModelLoadError(
            "invalid model artifact payload: expected a scikit-learn "
            "Pipeline"
        )
    if not callable(getattr(pipeline, "predict", None)) or not callable(
        getattr(pipeline, "predict_proba", None)
    ):
        raise ModelLoadError(
            "invalid model artifact pipeline: missing prediction methods"
        )
    try:
        classes = tuple(pipeline.classes_)
    except Exception as exc:
        raise ModelLoadError(
            "invalid model artifact pipeline: missing fitted classes"
        ) from exc
    if (
        len(classes) < 2
        or len(set(classes)) != len(classes)
        or not all(
            isinstance(label, str) and label in _SUPPORTED_LABEL_SET
            for label in classes
        )
    ):
        raise ModelLoadError(
            "invalid model artifact pipeline: unsupported or malformed "
            "class labels"
        )

    return config, pipeline
