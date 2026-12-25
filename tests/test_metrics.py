import numpy as np
import pytest

from fedkd_add.metrics import bootstrap_ci, compute_eer, compute_metrics, per_group_eer


def test_perfect_separation():
    labels = np.array([0] * 50 + [1] * 50)
    scores = np.concatenate([np.random.rand(50) * 0.4, 0.6 + np.random.rand(50) * 0.4])
    eer, thr = compute_eer(scores, labels)
    assert eer < 1e-6
    m = compute_metrics(scores, labels)
    assert m["auroc"] == pytest.approx(1.0)
    assert m["accuracy"] == pytest.approx(1.0)


def test_anti_correlated_scores_give_eer_near_one():
    """A model whose EER is > 50% is worse than random - the dissertation
    reported 63% OOD EER without flagging this; the metric must expose it."""
    labels = np.array([0] * 50 + [1] * 50)
    scores = np.concatenate([np.ones(50), np.zeros(50)])  # inverted
    eer, _ = compute_eer(scores, labels)
    assert eer > 0.9


def test_random_scores_eer_near_half():
    rng = np.random.default_rng(0)
    labels = rng.integers(0, 2, 4000)
    scores = rng.random(4000)
    eer, _ = compute_eer(scores, labels)
    assert 0.45 < eer < 0.55


def test_eer_rejects_non_binary_labels():
    with pytest.raises(ValueError):
        compute_eer(np.array([0.1, 0.2]), np.array([0, 2]))


def test_nonfinite_scores_yield_nan_metrics_not_exception():
    """Diverged models (e.g. over-noised DP runs) must record as NaN rows,
    never crash a sweep (2026-07-12 day-6 regression)."""
    labels = np.array([0, 1, 0, 1])
    scores = np.array([0.1, np.nan, 0.3, np.inf])
    m = compute_metrics(scores, labels)
    assert np.isnan(m["eer"]) and np.isnan(m["auroc"])
    assert m["n_nonfinite"] == 2
    with pytest.raises(ValueError, match="non-finite"):
        compute_eer(scores, labels)


def test_balanced_accuracy_exposes_majority_class_collapse():
    """90% spoof data + always-predict-spoof: accuracy looks great (0.9),
    balanced accuracy correctly reads 0.5."""
    labels = np.array([1] * 90 + [0] * 10)
    scores = np.ones(100) * 0.99
    m = compute_metrics(scores, labels)
    assert m["accuracy"] == pytest.approx(0.9)
    assert m["balanced_accuracy"] == pytest.approx(0.5)


def test_per_group_eer_pools_bonafide():
    rng = np.random.default_rng(1)
    labels = np.array([0] * 100 + [1] * 100)
    groups = np.array(["-"] * 100 + ["A01"] * 50 + ["A02"] * 50)
    scores = np.concatenate(
        [rng.random(100) * 0.3,          # bona-fide: low
         0.7 + rng.random(50) * 0.3,     # A01: separable
         rng.random(50) * 0.6]           # A02: overlapping
    )
    out = per_group_eer(scores, labels, groups)
    assert set(out) == {"A01", "A02"}
    assert out["A01"] < 0.05 < out["A02"]


def test_bootstrap_ci_contains_point():
    rng = np.random.default_rng(2)
    labels = rng.integers(0, 2, 500)
    # overlapping class-conditional score distributions -> non-degenerate EER
    scores = np.clip(0.25 * labels + rng.random(500) * 0.75, 0, 1)
    point, lo, hi = bootstrap_ci(scores, labels, metric="eer", n_boot=200, seed=0)
    assert lo <= point <= hi
    assert 0 <= lo < hi <= 1
    assert 0.05 < point < 0.5
