"""Methodology and calibration tests for the revised anomaly engine."""

from __future__ import annotations

import math
import random
from collections.abc import Callable
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any

import pytest

import fuckkit.anomaly.engine as engine_module
from fuckkit import (
    AnomalyConfigurationError,
    AnomalyDetector,
    AnomalyFitError,
    AnomalyModelConfig,
    AnomalyResult,
    AnomalyStatus,
    InsufficientReferenceDataError,
    ReferenceDataset,
    extract_anomaly_feature_tokens,
    prepare_reference_data,
)
from fuckkit.anomaly.dependencies import require_anomaly_dependencies
from fuckkit.anomaly.engine import (
    _calibration_folds,
    _calibration_rank,
    _deduplicate_reference_tokens,
    _fold_max_samples,
    _positive_finite_median,
    _select_calibration_threshold,
)
from fuckkit.anomaly.features import (
    _compute_profile_features,
    _token_equivalence_key,
)


def _make_references(size: int, seed: int) -> list[str]:
    codes = ("401", "403", "404", "429", "500", "502", "503", "504")
    services = (
        "gateway",
        "catalog",
        "orders",
        "billing",
        "inventory",
        "search",
        "ledger",
        "payments",
    )
    actions = (
        "routing",
        "loading",
        "indexing",
        "checking",
        "processing",
        "waiting",
    )
    resources = (
        "request",
        "product",
        "invoice",
        "page",
        "token",
        "scope",
        "batch",
    )
    references: list[str] = []
    for index in range(size):
        references.append(
            "HTTP "
            f"{codes[(index + seed) % len(codes)]} from "
            f"{services[(index // len(codes) + seed) % len(services)]} "
            f"service while {actions[(index * 3 + seed) % len(actions)]} "
            f"{resources[(index * 5 + seed) % len(resources)]} "
            f"slot {index + seed}"
        )
    return references


def _features_for_tokens(detector: AnomalyDetector, tokens: tuple[str, ...]):
    backend = require_anomaly_dependencies()
    state = detector._state
    assert state is not None
    return _compute_profile_features(
        backend,
        vectorizer=state.vectorizer,
        centroid=state.centroid,
        vocabulary=state.vocabulary,
        reference_size=state.reference_size,
        tokens=tokens,
    )[0]


@dataclass(frozen=True)
class _IndependentSpace:
    effective: tuple[tuple[str, ...], ...]
    vectorizer: Any
    vocabulary: dict[str, int]
    idf: Any
    matrix: Any
    centroid: Any
    reference_size: int


@dataclass(frozen=True)
class _IndependentCalibration:
    space: _IndependentSpace
    oof_scores: Any
    calibration_threshold: float
    final_features: Any
    final_model: Any
    isolation_threshold: float
    novelty_threshold: float


def _manual_deduplicate_reference_tokens(
    references: list[str],
) -> tuple[tuple[str, ...], ...]:
    """Independently apply token-equivalence deduplication from public tokens."""
    effective: list[tuple[str, ...]] = []
    seen: set[tuple[str, ...]] = set()
    for reference in references:
        tokens = extract_anomaly_feature_tokens(reference)
        key = tuple(sorted(tokens))
        if key in seen:
            continue
        seen.add(key)
        effective.append(tokens)
    return tuple(effective)


def _manual_calibration_folds(
    reference_size: int,
) -> tuple[tuple[int, ...], ...]:
    """Independently construct and validate deterministic modulo folds."""
    fold_count = min(5, reference_size)
    folds = tuple(
        tuple(
            index
            for index in range(reference_size)
            if index % fold_count == fold_index
        )
        for fold_index in range(fold_count)
    )
    held_out_indices = [index for fold in folds for index in fold]
    assert len(held_out_indices) == reference_size
    assert sorted(held_out_indices) == list(range(reference_size))
    for held_out in folds:
        held_out_set = set(held_out)
        training_indices = {
            index
            for index in range(reference_size)
            if index not in held_out_set
        }
        assert held_out_set.isdisjoint(training_indices)
        assert held_out_set | training_indices == set(
            range(reference_size)
        )
    return folds


def _exact_rank_oracle(
    reference_size: int,
    contamination: str,
) -> int:
    """Compute the calibration rank with independent exact integer arithmetic."""
    fraction = Fraction(contamination)
    numerator = (reference_size + 1) * (
        fraction.denominator - fraction.numerator
    )
    denominator = fraction.denominator
    rank = -(-numerator // denominator)
    return min(reference_size, rank)


def _manual_centroid(np, matrix, indices: tuple[int, ...]):
    """Build a normalized centroid from independently transformed rows."""
    selected = matrix[np.asarray(indices, dtype=int)]
    total = np.asarray(selected.sum(axis=0), dtype=float).ravel()
    norm = float(np.linalg.norm(total))
    assert math.isfinite(norm) and norm > 0.0
    return total / norm


def _manual_reference_space(references: list[str]) -> _IndependentSpace:
    """Independently fit TF-IDF and reconstruct matrix, IDF, and centroid."""
    import numpy as np
    from sklearn.feature_extraction.text import TfidfVectorizer

    effective = _manual_deduplicate_reference_tokens(references)
    reference_size = len(effective)
    vectorizer = TfidfVectorizer(
        analyzer=lambda tokens: tokens,
        lowercase=False,
        token_pattern=None,
    )
    matrix = vectorizer.fit_transform(effective)
    vocabulary = dict(vectorizer.vocabulary_)
    idf = np.asarray(vectorizer.idf_, dtype=float).ravel()
    assert matrix.shape == (reference_size, len(vocabulary))
    assert idf.shape == (len(vocabulary),)
    centroid = _manual_centroid(
        np, matrix, tuple(range(reference_size))
    )
    return _IndependentSpace(
        effective=effective,
        vectorizer=vectorizer,
        vocabulary=vocabulary,
        idf=idf,
        matrix=matrix,
        centroid=centroid,
        reference_size=reference_size,
    )


def _manual_features(
    space: _IndependentSpace,
    tokens: tuple[str, ...],
    centroid=None,
):
    """Compute approved feature equations from an independent TF-IDF space."""
    import numpy as np

    if centroid is None:
        centroid = space.centroid
    centroid_array = np.asarray(centroid, dtype=float)
    unseen_weight = math.log(1.0 + space.reference_size) + 1.0
    counts: dict[str, int] = {}
    for token in tokens:
        counts[token] = counts.get(token, 0) + 1

    known_norm_sq = 0.0
    unseen_norm_sq = 0.0
    known_dot = 0.0
    rarity_sum = 0.0
    for token, count in counts.items():
        index = space.vocabulary.get(token)
        if index is None:
            weight = float(count) * unseen_weight
            unseen_norm_sq += weight * weight
            rarity_sum += weight
        else:
            weight = float(count) * float(space.idf[index])
            known_norm_sq += weight * weight
            known_dot += weight * float(centroid_array[index])
            rarity_sum += weight
    norm = math.sqrt(known_norm_sq + unseen_norm_sq)
    similarity = 0.0 if norm == 0.0 else known_dot / norm
    centroid_novelty = 1.0 - min(1.0, max(0.0, similarity))
    token_rarity = rarity_sum / (
        len(tokens) * unseen_weight
    )
    token_rarity = min(1.0, max(0.0, token_rarity))
    return np.asarray(
        [centroid_novelty, token_rarity], dtype=float
    )


def _manual_calibration(
    references: list[str],
    config: AnomalyModelConfig,
) -> _IndependentCalibration:
    """Independently reconstruct the approved cross-fitted calibration."""
    import numpy as np
    from sklearn.ensemble import IsolationForest

    space = _manual_reference_space(references)
    reference_size = space.reference_size
    folds = _manual_calibration_folds(reference_size)
    oof_scores = np.full(reference_size, np.nan, dtype=float)
    for held_out in folds:
        held_out_set = set(held_out)
        training = tuple(
            index
            for index in range(reference_size)
            if index not in held_out_set
        )
        assert held_out_set.isdisjoint(training)
        assert sorted(tuple(held_out) + training) == list(
            range(reference_size)
        )
        fold_centroid = _manual_centroid(np, space.matrix, training)
        training_features = np.vstack(
            [
                _manual_features(
                    space, space.effective[index], fold_centroid
                )
                for index in training
            ]
        )
        held_out_features = np.vstack(
            [
                _manual_features(
                    space, space.effective[index], fold_centroid
                )
                for index in held_out
            ]
        )
        configured_max_samples = config.max_samples
        if isinstance(configured_max_samples, int) and not isinstance(
            configured_max_samples, bool
        ):
            fold_max_samples = min(
                configured_max_samples, len(training)
            )
        else:
            fold_max_samples = configured_max_samples
        fold_model = IsolationForest(
            n_estimators=config.n_estimators,
            max_samples=fold_max_samples,
            contamination=config.contamination,
            random_state=config.random_state,
        )
        fold_model.fit(training_features)
        training_isolation = -np.asarray(
            fold_model.score_samples(training_features), dtype=float
        ).ravel()
        held_out_isolation = -np.asarray(
            fold_model.score_samples(held_out_features), dtype=float
        ).ravel()
        isolation_scale = float(np.median(training_isolation))
        novelty_scale = float(
            np.median(np.max(training_features, axis=1))
        )
        assert isolation_scale > 0.0
        assert novelty_scale > 0.0
        combined = np.maximum(
            held_out_isolation / isolation_scale,
            np.max(held_out_features, axis=1) / novelty_scale,
        )
        oof_scores[np.asarray(held_out, dtype=int)] = combined

    assert bool(np.all(np.isfinite(oof_scores)))
    sorted_oof = np.sort(oof_scores)
    if config.contamination == "auto":
        threshold = float(sorted_oof[-1])
    else:
        rank = _exact_rank_oracle(
            reference_size, str(config.contamination)
        )
        threshold = float(sorted_oof[rank - 1])

    final_centroid = _manual_centroid(
        np, space.matrix, tuple(range(reference_size))
    )
    final_features = np.vstack(
        [
            _manual_features(space, tokens, final_centroid)
            for tokens in space.effective
        ]
    )
    final_model = IsolationForest(
        n_estimators=config.n_estimators,
        max_samples=config.max_samples,
        contamination=config.contamination,
        random_state=config.random_state,
    )
    final_model.fit(final_features)
    final_isolation = -np.asarray(
        final_model.score_samples(final_features), dtype=float
    ).ravel()
    isolation_threshold = float(np.median(final_isolation)) * threshold
    novelty_threshold = (
        float(np.median(np.max(final_features, axis=1))) * threshold
    )
    return _IndependentCalibration(
        space=space,
        oof_scores=oof_scores,
        calibration_threshold=threshold,
        final_features=final_features,
        final_model=final_model,
        isolation_threshold=isolation_threshold,
        novelty_threshold=novelty_threshold,
    )


def _assert_independent_calibration_parity(
    detector: AnomalyDetector,
    expected: _IndependentCalibration,
) -> None:
    assert detector.reference_size == expected.space.reference_size
    state = detector._state
    assert state is not None
    assert state.vectorizer.vocabulary_ == expected.space.vocabulary
    assert state.vectorizer.idf_ == pytest.approx(
        expected.space.idf, rel=1e-12, abs=1e-15
    )
    assert state.centroid == pytest.approx(
        expected.space.centroid, rel=1e-12, abs=1e-15
    )
    assert detector.isolation_threshold == pytest.approx(
        expected.isolation_threshold, rel=1e-9, abs=1e-12
    )
    assert detector.novelty_threshold == pytest.approx(
        expected.novelty_threshold, rel=1e-9, abs=1e-12
    )


def test_full_centroid_training_and_inference_feature_parity(
    synthetic_anomaly_references: Callable[[], list[str]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("sklearn")
    np = pytest.importorskip("numpy")
    from sklearn.ensemble import IsolationForest

    references = synthetic_anomaly_references()
    captured_features: list[object] = []
    original_fit = IsolationForest.fit

    def recording_fit(self, features, y=None, sample_weight=None):
        fitted = original_fit(self, features, y, sample_weight)
        captured_features.append(np.asarray(features, dtype=float).copy())
        return fitted

    monkeypatch.setattr(IsolationForest, "fit", recording_fit)
    config = AnomalyModelConfig(
        n_estimators=12,
        max_samples=9,
        contamination=0.1,
        random_state=7,
    )
    detector = AnomalyDetector(config).fit(references)

    assert len(captured_features) == min(5, len(references)) + 1
    final_training_features = captured_features[-1]
    assert final_training_features.shape == (len(references), 2)
    state = detector._state
    assert state is not None
    for index, description in enumerate(references):
        result = detector.predict(description)
        training_row = final_training_features[index]
        assert result.profile_novelty == pytest.approx(
            float(training_row.max()), abs=1e-12
        )
        expected_isolation = -float(
            state.model.score_samples(training_row.reshape(1, -1))[0]
        )
        assert result.isolation_score == pytest.approx(
            expected_isolation, abs=1e-12
        )
        assert result.anomaly_score == pytest.approx(
            max(
                result.isolation_score / result.isolation_threshold,
                result.profile_novelty / result.novelty_threshold,
            ),
            abs=1e-12,
        )


def test_oov_monotonicity_and_all_unseen_and_long_description_cases(
    synthetic_anomaly_references: Callable[[], list[str]],
) -> None:
    pytest.importorskip("sklearn")
    references = synthetic_anomaly_references()
    manual_space = _manual_reference_space(references)
    detector = AnomalyDetector(
        AnomalyModelConfig(
            n_estimators=12,
            contamination=0.1,
            random_state=19,
        )
    ).fit(references)

    base_tokens = extract_anomaly_feature_tokens(
        "HTTP 404 from catalog service while loading missing product"
    )
    base_features = _features_for_tokens(detector, base_tokens)
    one_oov_tokens = base_tokens + ("zqxvquux",)
    one_oov_features = _features_for_tokens(detector, one_oov_tokens)
    many_oov_tokens = base_tokens + ("zqxvquux", "quantumflux", "blorptoken")
    many_oov_features = _features_for_tokens(detector, many_oov_tokens)

    assert one_oov_features[0] >= base_features[0] - 1e-12
    assert one_oov_features[1] >= base_features[1] - 1e-12
    assert one_oov_features.max() >= base_features.max() - 1e-12
    assert many_oov_features[0] >= one_oov_features[0] - 1e-12
    assert many_oov_features.max() >= one_oov_features.max() - 1e-12

    all_unseen_tokens = ("zqxvquux", "quantumflux")
    all_unseen_features = _features_for_tokens(
        detector, all_unseen_tokens
    )
    assert all_unseen_features[0] == pytest.approx(1.0)
    assert all_unseen_features[1] == pytest.approx(1.0)
    all_unseen_result = detector.predict("zqxvquux quantumflux")
    assert all_unseen_result.profile_novelty == pytest.approx(1.0)

    long_known_text = " ".join(references)
    long_known_tokens = extract_anomaly_feature_tokens(long_known_text)
    assert len(long_known_tokens) > 10
    long_known_features = _features_for_tokens(
        detector, long_known_tokens
    )
    long_oov_features = _features_for_tokens(
        detector, long_known_tokens + ("zqxvquux",)
    )
    assert long_oov_features[0] >= long_known_features[0] - 1e-12
    assert long_oov_features[1] >= long_known_features[1] - 1e-12
    assert long_oov_features.max() >= long_known_features.max() - 1e-12

    long_all_unseen_tokens = tuple(
        f"unseen{i}" for i in range(60)
    )
    long_all_unseen_features = _features_for_tokens(
        detector, long_all_unseen_tokens
    )
    assert long_all_unseen_features[0] == pytest.approx(1.0)
    assert long_all_unseen_features[1] == pytest.approx(1.0)

    long_known_result = detector.predict(long_known_text)
    long_oov_result = detector.predict(long_known_text + " zqxvquux")
    assert long_oov_result.profile_novelty >= (
        long_known_result.profile_novelty - 1e-12
    )

    for tokens in (
        base_tokens,
        one_oov_tokens,
        many_oov_tokens,
        all_unseen_tokens,
        long_known_tokens,
        long_known_tokens + ("zqxvquux",),
        ("http", "http", "404"),
    ):
        observed = _features_for_tokens(detector, tokens)
        expected = _manual_features(manual_space, tokens)
        assert observed == pytest.approx(expected, abs=1e-12)


def test_token_equivalent_reference_deduplication_and_effective_count(
    tmp_path: Path,
) -> None:
    pytest.importorskip("sklearn")
    raw_references = [
        "Alpha beta gamma",
        "gamma beta alpha",
        "ALPHA beta gamma.",
        "beta gamma delta",
        "gamma delta epsilon",
        "delta epsilon zeta",
        "epsilon zeta eta",
    ]
    dataset = prepare_reference_data(raw_references)
    assert isinstance(dataset, ReferenceDataset)
    assert dataset.size == 7
    assert dataset.duplicates_removed == 0

    effective = _deduplicate_reference_tokens(dataset.descriptions)
    manual_effective = _manual_deduplicate_reference_tokens(
        raw_references
    )
    assert manual_effective == tuple(effective)
    assert len(manual_effective) == 5
    expected_size = len(manual_effective)
    assert effective[0] == ("alpha", "beta", "gamma")
    assert manual_effective[0] == ("alpha", "beta", "gamma")
    assert _token_equivalence_key(("beta", "alpha")) == (
        "alpha",
        "beta",
    )

    too_large = AnomalyDetector(
        AnomalyModelConfig(
            n_estimators=8,
            max_samples=6,
            random_state=3,
        )
    )
    with pytest.raises(AnomalyConfigurationError):
        too_large.fit(raw_references)

    config = AnomalyModelConfig(
        n_estimators=8,
        max_samples=5,
        contamination=0.2,
        random_state=3,
    )
    detector = AnomalyDetector(config).fit(raw_references)
    assert detector.reference_size == expected_size
    result = detector.predict("alpha beta gamma")
    assert result.reference_size == expected_size

    artifact = tmp_path / "deduplicated.fuckanomaly"
    detector.save(artifact)
    loaded = AnomalyDetector.load(artifact)
    assert loaded.reference_size == expected_size
    assert loaded.predict("alpha beta gamma") == result

    before = detector.predict("alpha beta gamma")
    collapsed_below_minimum = [
        "alpha beta",
        "beta alpha",
        "BETA ALPHA",
        "alpha beta.",
        "beta alpha!",
    ]
    with pytest.raises(InsufficientReferenceDataError):
        detector.fit(collapsed_below_minimum)
    assert detector.predict("alpha beta gamma") == before


def test_calibration_folds_and_fold_max_samples_are_deterministic() -> None:
    for reference_size in (5, 7, 12, 13):
        folds = _calibration_folds(reference_size)
        manual_folds = _manual_calibration_folds(reference_size)
        assert folds == manual_folds
        assert len(folds) == min(5, reference_size)
        flattened = [index for fold in folds for index in fold]
        assert sorted(flattened) == list(range(reference_size))
        for fold_index, fold in enumerate(folds):
            assert fold == tuple(
                index
                for index in range(reference_size)
                if index % min(5, reference_size) == fold_index
            )

    assert _fold_max_samples(20, 8) == 8
    assert _fold_max_samples(5, 8) == 5
    assert _fold_max_samples("auto", 8) == "auto"
    assert _fold_max_samples(0.5, 8) == 0.5
    with pytest.raises(ValueError):
        _calibration_folds(0)


@pytest.mark.parametrize(
    ("reference_size", "contamination", "expected"),
    [
        (99, "0.45", 55),
        (179, "0.45", 99),
        (149, "0.18", 123),
        (99, "0.449999999999", 56),
        (99, "0.450000000001", 55),
        (12, "1e-12", 12),
        (5, "0.5", 3),
        (12, "0.5", 7),
        (100, "0.5", 51),
        (1, "0.5", 1),
        (5, "0.000000000000001", 5),
    ],
)
def test_calibration_rank_boundaries_match_exact_oracle(
    reference_size: int,
    contamination: str,
    expected: int,
) -> None:
    assert (
        _exact_rank_oracle(reference_size, contamination) == expected
    )
    assert (
        _calibration_rank(reference_size, float(contamination))
        == expected
    )


def test_calibration_rank_matches_exact_oracle_across_grid() -> None:
    for reference_size in range(5, 201):
        for hundredths in range(1, 51):
            contamination = f"{hundredths / 100:.2f}"
            assert _calibration_rank(
                reference_size, float(contamination)
            ) == _exact_rank_oracle(reference_size, contamination)


def test_calibration_rank_threshold_indexing_ties_and_auto() -> None:
    pytest.importorskip("sklearn")
    backend = require_anomaly_dependencies()
    np = backend.numpy

    expected_ranks = {
        (5, "0.5"): 3,
        (5, "0.05"): 5,
        (12, "0.1"): 12,
        (20, "0.25"): 16,
        (100, "0.1"): 91,
        (100, "0.05"): 96,
    }
    for (reference_size, contamination), expected in expected_ranks.items():
        assert _exact_rank_oracle(
            reference_size, contamination
        ) == expected
        assert (
            _calibration_rank(reference_size, float(contamination))
            == expected
        )
    for invalid_size, invalid_contamination in (
        (0, 0.1),
        (-1, 0.1),
        (5, 0.0),
        (5, -0.1),
        (5, 0.5000001),
        (5, float("nan")),
        (5, float("inf")),
    ):
        with pytest.raises(ValueError):
            _calibration_rank(
                invalid_size, invalid_contamination
            )

    for reference_size, contamination, expected in (
        (99, 0.45, 55.0),
        (179, 0.45, 99.0),
        (149, 0.18, 123.0),
    ):
        ordered_scores = np.arange(
            1, reference_size + 1, dtype=float
        )
        assert _select_calibration_threshold(
            backend,
            ordered_scores,
            reference_size=reference_size,
            contamination=contamination,
        ) == pytest.approx(expected)
    assert _select_calibration_threshold(
        backend,
        np.arange(1, 100, dtype=float),
        reference_size=99,
        contamination="auto",
    ) == pytest.approx(99.0)

    tied_scores = np.array([4.0, 1.0, 2.0, 2.0, 3.0])
    assert _select_calibration_threshold(
        backend,
        tied_scores,
        reference_size=5,
        contamination=0.5,
    ) == pytest.approx(2.0)
    assert _select_calibration_threshold(
        backend,
        tied_scores,
        reference_size=5,
        contamination="auto",
    ) == pytest.approx(4.0)

    with pytest.raises(AnomalyFitError):
        _select_calibration_threshold(
            backend,
            np.array([1.0, np.nan, 2.0, 3.0, 4.0]),
            reference_size=5,
            contamination=0.1,
        )
    with pytest.raises(AnomalyFitError):
        _select_calibration_threshold(
            backend,
            np.zeros(5),
            reference_size=5,
            contamination="auto",
        )

    assert _positive_finite_median(
        backend,
        np.array([1e-300, 1e-300]),
        context="tiny positive median",
    ) == pytest.approx(1e-300)
    for invalid in (
        np.zeros(5),
        np.array([-2.0, -1.0]),
        np.array([1.0, np.inf]),
    ):
        with pytest.raises(AnomalyFitError):
            _positive_finite_median(
                backend,
                invalid,
                context="degenerate median",
            )

    result = AnomalyResult(
        original_description="equality stays normal",
        status=AnomalyStatus.NORMAL,
        anomaly_score=1.0,
        score_threshold=1.0,
        config=AnomalyModelConfig(),
        reference_size=5,
        isolation_score=1.0,
        isolation_threshold=1.0,
        profile_novelty=0.5,
        novelty_threshold=1.0,
    )
    assert result.is_anomaly is False
    with pytest.raises(ValueError):
        AnomalyResult(
            original_description="strictly greater only",
            status=AnomalyStatus.ANOMALY,
            anomaly_score=1.0,
            score_threshold=1.0,
            config=AnomalyModelConfig(),
            reference_size=5,
            isolation_score=1.0,
            isolation_threshold=1.0,
            profile_novelty=0.5,
            novelty_threshold=1.0,
        )


def test_cross_fitted_calibration_matches_explicit_equations(
    synthetic_anomaly_references: Callable[[], list[str]],
) -> None:
    pytest.importorskip("sklearn")
    references = synthetic_anomaly_references()
    for contamination in (0.25, "auto"):
        config = AnomalyModelConfig(
            n_estimators=9,
            max_samples=7,
            contamination=contamination,
            random_state=13,
        )
        detector = AnomalyDetector(config).fit(references)
        expected = _manual_calibration(references, config)
        _assert_independent_calibration_parity(detector, expected)


def test_cross_fitted_calibration_uses_exact_boundary_rank() -> None:
    pytest.importorskip("sklearn")
    np = pytest.importorskip("numpy")
    references = _make_references(99, 0)
    config = AnomalyModelConfig(
        n_estimators=9,
        max_samples="auto",
        contamination=0.45,
        random_state=13,
    )
    detector = AnomalyDetector(config).fit(references)
    expected = _manual_calibration(references, config)
    sorted_oof = np.sort(expected.oof_scores)
    assert sorted_oof[54] != sorted_oof[55]
    assert expected.calibration_threshold == pytest.approx(
        sorted_oof[54], rel=1e-12, abs=1e-15
    )
    _assert_independent_calibration_parity(detector, expected)


@pytest.mark.parametrize(
    ("reference_size", "seed", "contamination"),
    [
        (5, 0, 0.05),
        (12, 1, 0.25),
        (50, 42, "auto"),
        (5, 42, 0.5),
        (12, 7, "auto"),
        (50, 0, 0.1),
    ],
)
def test_multiple_sizes_seeds_and_contamination_values_are_deterministic(
    reference_size: int,
    seed: int,
    contamination: float | str,
) -> None:
    pytest.importorskip("sklearn")
    references = _make_references(reference_size, seed)
    config = AnomalyModelConfig(
        n_estimators=6,
        contamination=contamination,
        random_state=seed,
    )
    detector = AnomalyDetector(config).fit(references)
    assert detector.reference_size == reference_size
    assert detector.isolation_threshold is not None
    assert math.isfinite(detector.isolation_threshold)
    assert detector.isolation_threshold > 0.0
    assert detector.novelty_threshold is not None
    assert math.isfinite(detector.novelty_threshold)
    assert detector.novelty_threshold > 0.0
    first_result = detector.predict(references[0])
    first_thresholds = (
        detector.isolation_threshold,
        detector.novelty_threshold,
    )

    assert detector.fit(references) is detector
    assert (
        detector.isolation_threshold,
        detector.novelty_threshold,
    ) == first_thresholds
    assert detector.predict(references[0]) == first_result


def test_homogeneous_and_heterogeneous_references_fit_deterministically(
    synthetic_anomaly_references: Callable[[], list[str]],
) -> None:
    pytest.importorskip("sklearn")
    homogeneous = [f"disk failure slot {index}" for index in range(1, 6)]
    heterogeneous = synthetic_anomaly_references()
    cases = (
        (
            homogeneous,
            AnomalyModelConfig(
                n_estimators=10,
                max_samples=5,
                contamination=0.2,
                random_state=5,
            ),
            homogeneous[0],
        ),
        (
            heterogeneous,
            AnomalyModelConfig(
                n_estimators=10,
                max_samples=8,
                contamination=0.25,
                random_state=5,
            ),
            heterogeneous[0],
        ),
    )
    for references, config, query in cases:
        detector = AnomalyDetector(config).fit(references)
        first_prediction = detector.predict(query)
        first_state = (
            detector.reference_size,
            detector.isolation_threshold,
            detector.novelty_threshold,
        )
        detector.fit(references)
        assert (
            detector.reference_size,
            detector.isolation_threshold,
            detector.novelty_threshold,
        ) == first_state
        assert detector.predict(query) == first_prediction


def test_degenerate_scale_failure_preserves_previous_state(
    synthetic_anomaly_references: Callable[[], list[str]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("sklearn")
    references = synthetic_anomaly_references()
    config = AnomalyModelConfig(
        n_estimators=9,
        contamination=0.1,
        random_state=17,
    )
    detector = AnomalyDetector(config).fit(references)
    query = "HTTP 404 from catalog service while loading missing product"
    previous = detector.predict(query)

    np = pytest.importorskip("numpy")
    from sklearn.ensemble import IsolationForest

    def zero_score_samples(self, features):
        return np.zeros(len(features), dtype=float)

    with monkeypatch.context() as patch:
        patch.setattr(
            IsolationForest, "score_samples", zero_score_samples
        )
        with pytest.raises(AnomalyFitError, match="isolation-score median"):
            detector.fit(references)
    assert detector.predict(query) == previous

    original_features_builder = engine_module._build_reference_features

    def zero_features(
        backend,
        *,
        vectorizer,
        vocabulary,
        centroid,
        reference_size,
        token_lists,
    ):
        return backend.numpy.zeros((len(token_lists), 2), dtype=float)

    with monkeypatch.context() as patch:
        patch.setattr(
            engine_module,
            "_build_reference_features",
            zero_features,
        )
        with pytest.raises(
            AnomalyFitError, match="profile-novelty median"
        ):
            detector.fit(references)
    assert detector.predict(query) == previous
    assert (
        engine_module._build_reference_features
        is original_features_builder
    )
