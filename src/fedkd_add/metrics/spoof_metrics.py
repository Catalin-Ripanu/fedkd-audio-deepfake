"""Evaluation metrics for spoofing detection.

The dissertation defined EER as (FAR + FRR) / 2 without specifying the
operating threshold - that formula is only correct AT the threshold where
FAR = FRR. Here EER is computed properly from the ROC curve (the standard
in the ASVspoof literature), with linear interpolation of the crossing
point. Scores are P(spoof); label 1 = spoof.

Also provided: AUROC, accuracy, balanced accuracy, F1 (needed because both
datasets are class-imbalanced and plain accuracy is misleading), per-group
EER breakdowns (per attack system / per speaker), and a bootstrap CI helper
so the paper can report uncertainty instead of bare point estimates.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    balanced_accuracy_score,
    f1_score,
    roc_auc_score,
    roc_curve,
)


def compute_eer(scores: np.ndarray, labels: np.ndarray) -> tuple[float, float]:
    """ROC-based EER. Returns (eer, threshold).

    ``labels``: 1 = spoof (positive), 0 = bona-fide. ``scores``: higher =
    more likely spoof. Linear interpolation of the FPR / FNR crossing.
    """
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    if set(np.unique(labels)) - {0, 1}:
        raise ValueError("labels must be binary 0/1")
    if not np.isfinite(scores).all():
        raise ValueError(
            "scores contain non-finite values (diverged model?) - "
            "compute_metrics() reports such runs as NaN instead of raising"
        )
    fpr, tpr, thr = roc_curve(labels, scores, pos_label=1)
    fnr = 1.0 - tpr
    diff = fnr - fpr
    sign_change = np.diff(np.sign(diff)) != 0
    idx = int(np.argwhere(sign_change)[0, 0]) if np.any(sign_change) else int(
        np.argmin(np.abs(diff))
    )
    # linear interpolation between idx and idx+1
    if idx + 1 < len(fpr) and diff[idx] != diff[idx + 1]:
        t = diff[idx] / (diff[idx] - diff[idx + 1])
        eer = fpr[idx] + t * (fpr[idx + 1] - fpr[idx])
        # sklearn sets thr[0] = inf; keep the threshold finite
        if np.isfinite(thr[idx]) and np.isfinite(thr[idx + 1]):
            threshold = thr[idx] + t * (thr[idx + 1] - thr[idx])
        else:
            threshold = thr[idx + 1]
    else:
        eer = (fpr[idx] + fnr[idx]) / 2.0
        threshold = thr[idx]
    return float(eer), float(threshold)


def compute_metrics(scores: np.ndarray, labels: np.ndarray) -> dict:
    """Full metric suite from P(spoof) scores; decision threshold 0.5.

    Non-finite scores (a diverged model, e.g. an over-noised DP run) yield
    NaN metrics plus an ``n_nonfinite`` count instead of an exception, so a
    sweep records the divergence as a data point rather than killing the
    whole job chain (regression: 2026-07-12 DP sigma=0.1 crash).
    """
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    n_nonfinite = int((~np.isfinite(scores)).sum())
    if n_nonfinite:
        nan = float("nan")
        return {
            "accuracy": nan, "balanced_accuracy": nan, "f1_spoof": nan,
            "auroc": nan, "eer": nan, "eer_threshold": nan,
            "n": int(len(labels)), "n_nonfinite": n_nonfinite,
        }
    preds = (scores >= 0.5).astype(int)
    eer, thr = compute_eer(scores, labels)
    return {
        "accuracy": float((preds == labels).mean()),
        "balanced_accuracy": float(balanced_accuracy_score(labels, preds)),
        "f1_spoof": float(f1_score(labels, preds, pos_label=1, zero_division=0)),
        "auroc": float(roc_auc_score(labels, scores)),
        "eer": float(eer),
        "eer_threshold": float(thr),
        "n": int(len(labels)),
    }


def per_group_eer(scores: np.ndarray, labels: np.ndarray, groups: np.ndarray) -> dict:
    """EER computed per group, pooling ALL bona-fide with each group's spoofs.

    Standard per-attack breakdown protocol: for attack A, use every
    bona-fide trial plus the spoof trials of system A.
    """
    scores = np.asarray(scores)
    labels = np.asarray(labels)
    groups = np.asarray(groups)
    bona = labels == 0
    out = {}
    for g in sorted(set(groups[labels == 1])):
        mask = bona | ((labels == 1) & (groups == g))
        if len(np.unique(labels[mask])) < 2:
            continue
        eer, _ = compute_eer(scores[mask], labels[mask])
        out[str(g)] = float(eer)
    return out


def bootstrap_ci(
    scores: np.ndarray,
    labels: np.ndarray,
    metric: str = "eer",
    n_boot: int = 1000,
    ci: float = 0.95,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Percentile bootstrap CI for eer or auroc. Returns (point, lo, hi)."""
    rng = np.random.default_rng(seed)
    scores = np.asarray(scores)
    labels = np.asarray(labels)
    n = len(labels)

    def _stat(s, l):
        if metric == "eer":
            return compute_eer(s, l)[0]
        if metric == "auroc":
            return roc_auc_score(l, s)
        raise ValueError(metric)

    point = _stat(scores, labels)
    stats = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        if len(np.unique(labels[idx])) < 2:
            continue
        stats.append(_stat(scores[idx], labels[idx]))
    lo, hi = np.percentile(stats, [(1 - ci) / 2 * 100, (1 + ci) / 2 * 100])
    return float(point), float(lo), float(hi)
