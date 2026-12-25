"""Paired trial- or speaker-level bootstrap comparison between two methods.

Both methods are expected to be evaluated on the same trials, so every bootstrap
replicate is shared by the two systems. The loader verifies label order, but
retained NPZ files contain no trial identifiers, so exact utterance identity
cannot be independently established from these archives alone. For In-the-Wild,
speaker-level resampling samples speakers with replacement and includes every
utterance from each sampled speaker. This preserves within-speaker dependence.

    python scripts/compare_scores.py \
        --a results/centralized_mfcc/resnet18 --b results/flkd_r18/resnet18_fl_kd_by_attack \
        --split out_domain

`--a/--b` are `<exp_dir>/<tag_prefix>`; runs are matched BY SEED (seedNN in
the tag), each matched pair is compared, and the per-seed deltas are
summarized. Delta = metric(A) - metric(B): negative dEER means A is better.

Caveat printed with every result: bootstrap CIs capture eval-set sampling
uncertainty for fixed score vectors only; training-seed variability is
reported separately as the across-seed spread (3 seeds).
"""

from __future__ import annotations

import argparse
import hashlib
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import REPO_ROOT  # noqa: E402

from fedkd_add.metrics import compute_eer  # noqa: E402


def _validate_vector(name: str, values: np.ndarray, *, finite: bool = True) -> np.ndarray:
    array = np.asarray(values)
    if array.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional")
    if len(array) == 0:
        raise ValueError(f"{name} must not be empty")
    if finite:
        try:
            is_finite = np.isfinite(array)
        except TypeError as exc:
            raise ValueError(f"{name} must be numeric") from exc
        if not np.all(is_finite):
            raise ValueError(f"{name} must contain only finite values")
    return array


def _cluster_index_sets(groups: np.ndarray) -> list[np.ndarray]:
    group_values = _validate_vector("groups", groups, finite=False)
    missing = pd.isna(group_values)
    blank = np.asarray([not str(value).strip() for value in group_values])
    if np.any(missing | blank):
        raise ValueError("groups must not contain missing or blank values")

    _, inverse = np.unique(group_values.astype(str), return_inverse=True)
    clusters = [np.flatnonzero(inverse == index) for index in range(inverse.max() + 1)]
    if len(clusters) < 2:
        raise ValueError("speaker bootstrap requires at least two unique groups")
    return clusters


def _draw_cluster_resample_indices(
    cluster_indices: list[np.ndarray], rng: np.random.Generator,
) -> np.ndarray:
    """Sample clusters with replacement and retain every member of each draw."""
    draws = rng.integers(0, len(cluster_indices), size=len(cluster_indices))
    return np.concatenate([cluster_indices[index] for index in draws])


def _load_manifest(path: Path, split: str = "eval") -> dict:
    required = {"path", "label", "speaker", "attack", "split"}
    frame = pd.read_csv(path)
    missing_columns = sorted(required - set(frame.columns))
    if missing_columns:
        raise ValueError(f"manifest is missing required columns: {missing_columns}")

    frame = frame.loc[frame["split"] == split].reset_index(drop=True)
    if frame.empty:
        raise ValueError(f"manifest has no rows for split {split!r}")
    labels = _validate_vector("manifest labels", frame["label"].to_numpy())
    groups = _validate_vector("manifest speakers", frame["speaker"].to_numpy(), finite=False)
    _cluster_index_sets(groups)
    return {
        "labels": labels,
        "groups": groups,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "path": path,
    }


def _validate_manifest_alignment(manifest: dict, labels: np.ndarray) -> None:
    if len(manifest["labels"]) != len(labels):
        raise ValueError(
            f"manifest/score length mismatch: {len(manifest['labels'])} != {len(labels)}"
        )
    if not np.array_equal(manifest["labels"], labels):
        raise ValueError("manifest labels do not match score labels in row order")


def paired_bootstrap(
    scores_a: np.ndarray,
    scores_b: np.ndarray,
    labels: np.ndarray,
    metric: str = "eer",
    n_boot: int = 1000,
    seed: int = 0,
    groups: np.ndarray | None = None,
    max_attempts: int | None = None,
) -> dict:
    """Paired bootstrap of delta = metric(A) - metric(B) on shared trials.

    Returns point delta, percentile CI95, and a two-sided bootstrap p-value
    (2 * min(P(delta<=0), P(delta>=0)), floored at 2/n_boot and reported as an
    upper bound when one tail has zero replicates).
    """
    scores_a = _validate_vector("scores_a", scores_a)
    scores_b = _validate_vector("scores_b", scores_b)
    labels = _validate_vector("labels", labels)
    if len(scores_a) != len(scores_b) or len(scores_a) != len(labels):
        raise ValueError("A, B and labels must be the same trials")
    if len(np.unique(labels)) != 2:
        raise ValueError("labels must contain exactly two classes")
    if metric not in {"eer", "auroc"}:
        raise ValueError("metric must be 'eer' or 'auroc'")
    if not isinstance(n_boot, int) or n_boot <= 0:
        raise ValueError("n_boot must be a positive integer")
    if max_attempts is None:
        max_attempts = max(n_boot * 100, n_boot + 1000)
    if not isinstance(max_attempts, int) or max_attempts <= 0:
        raise ValueError("max_attempts must be a positive integer")

    clusters = None
    if groups is not None:
        groups = _validate_vector("groups", groups, finite=False)
        if len(groups) != len(labels):
            raise ValueError("groups and labels must be the same trials")
        clusters = _cluster_index_sets(groups)

    def _stat(s, l):
        return compute_eer(s, l)[0] if metric == "eer" else roc_auc_score(l, s)

    point = _stat(scores_a, labels) - _stat(scores_b, labels)
    rng = np.random.default_rng(seed)
    n = len(labels)
    deltas = []
    attempts = 0
    rejected = 0
    while len(deltas) < n_boot and attempts < max_attempts:
        attempts += 1
        idx = (
            rng.integers(0, n, size=n)
            if clusters is None
            else _draw_cluster_resample_indices(clusters, rng)
        )
        if len(np.unique(labels[idx])) < 2:
            rejected += 1
            continue
        deltas.append(_stat(scores_a[idx], labels[idx]) - _stat(scores_b[idx], labels[idx]))
    if len(deltas) < n_boot:
        raise RuntimeError(
            f"could not obtain {n_boot} valid bootstrap replicates in {max_attempts} attempts"
        )
    deltas = np.asarray(deltas)
    lo, hi = np.percentile(deltas, [2.5, 97.5])
    n_le = int((deltas <= 0).sum())
    n_ge = int((deltas >= 0).sum())
    p = min(1.0, 2 * min(n_le / n_boot, n_ge / n_boot))
    p = min(1.0, max(p, 2.0 / n_boot))
    p_boot_is_bound = min(n_le, n_ge) == 0
    return {
        "delta": float(point),
        "ci95": [float(lo), float(hi)],
        "p_boot": float(p),
        "p_boot_is_bound": p_boot_is_bound,
        "n_trials": int(n),
        "n_boot": int(n_boot),
        "n_rejected": int(rejected),
        "bootstrap_unit": "trial" if clusters is None else "speaker",
        "n_clusters": None if clusters is None else int(len(clusters)),
    }


def _find_runs(spec: str, split: str) -> dict[str, Path]:
    """'results/exp/tagprefix' -> {seed: npz_path}."""
    spec_path = REPO_ROOT / spec
    exp_dir, prefix = spec_path.parent, spec_path.name
    out = {}
    for f in sorted(exp_dir.glob(f"{prefix}*_scores_{split}.npz")):
        m = re.search(r"seed(\d+)", f.name)
        if m:
            out[m.group(1)] = f
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True, help="results/<exp>/<tag_prefix> (method A)")
    ap.add_argument("--b", required=True, help="results/<exp>/<tag_prefix> (method B)")
    ap.add_argument("--split", default="out_domain", choices=("in_domain", "out_domain"))
    ap.add_argument("--metric", default="eer", choices=("eer", "auroc"))
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--bootstrap-unit", default="trial", choices=("trial", "speaker"))
    ap.add_argument("--manifest", help="CSV manifest required for speaker bootstrap")
    args = ap.parse_args(argv)

    if args.bootstrap_unit == "speaker" and not args.manifest:
        ap.error("--manifest is required when --bootstrap-unit=speaker")

    manifest = None
    if args.manifest:
        manifest_path = Path(args.manifest)
        if not manifest_path.is_absolute():
            manifest_path = REPO_ROOT / manifest_path
        try:
            manifest = _load_manifest(manifest_path)
        except (OSError, ValueError) as exc:
            raise SystemExit(f"invalid manifest: {exc}") from exc

    runs_a, runs_b = _find_runs(args.a, args.split), _find_runs(args.b, args.split)
    common = sorted(set(runs_a) & set(runs_b))
    if not common:
        raise SystemExit(
            f"no seed-matched score files: A has {sorted(runs_a)}, B has {sorted(runs_b)} "
            f"(run scripts/rescore_checkpoints.py first?)"
        )

    print(f"paired {args.bootstrap_unit} bootstrap ({args.metric}, {args.split}), delta = A - B, "
          f"A = {args.a}, B = {args.b}")
    print("  note: label equality verifies class order only; retained NPZ files store no trial identifiers")
    if manifest is not None:
        print(
            f"  manifest: {args.manifest}  sha256={manifest['sha256']}  "
            f"trials={len(manifest['labels'])}  "
            f"speakers={len(np.unique(manifest['groups'].astype(str)))}"
        )
    per_seed, ci_excludes_zero = [], []
    for s in common:
        with np.load(runs_a[s]) as za, np.load(runs_b[s]) as zb:
            if not np.array_equal(za["labels"], zb["labels"]):
                raise SystemExit(f"seed {s}: A and B were not scored on identical trials")
            if manifest is not None:
                try:
                    _validate_manifest_alignment(manifest, za["labels"])
                except ValueError as exc:
                    raise SystemExit(f"seed {s}: {exc}") from exc
            r = paired_bootstrap(
                za["scores"], zb["scores"], za["labels"],
                metric=args.metric, n_boot=args.n_boot, seed=args.seed,
                groups=None if args.bootstrap_unit == "trial" else manifest["groups"],
            )
        per_seed.append(r["delta"])
        excl = not (r["ci95"][0] <= 0 <= r["ci95"][1])
        ci_excludes_zero.append(excl)
        p_relation = "<=" if r["p_boot_is_bound"] else "="
        print(f"  seed {s}: d = {100*r['delta']:+.2f} pp  "
              f"CI95 [{100*r['ci95'][0]:+.2f}, {100*r['ci95'][1]:+.2f}]  "
              f"p_boot {p_relation} {r['p_boot']:.3f}  valid={r['n_boot']}  "
              f"rejected={r['n_rejected']}{'  (CI excludes 0)' if excl else ''}")
    arr = 100 * np.asarray(per_seed)
    spread = arr.std(ddof=1) if len(arr) > 1 else 0.0
    consistent = "all same sign" if (np.all(arr < 0) or np.all(arr > 0)) else "MIXED sign"
    print(f"  across seeds: mean d = {arr.mean():+.2f} pp (std {spread:.2f}"
          f" over {len(arr)} seeds) — {consistent}")
    print(
        f"  note: {args.bootstrap_unit}-level CIs cover eval-set sampling for fixed "
        "score vectors only; seed spread is conditional on each family's partition "
        "and teacher protocol, not end-to-end training variability — neither is an "
        "algorithm-population significance test."
    )
    print(f"  LaTeX: ${arr.mean():+.2f}$\\,pp (seed std ${spread:.2f}$; "
            f"{args.bootstrap_unit}-level CI excludes 0 in "
            f"{sum(ci_excludes_zero)}/{len(common)} seeds)")


if __name__ == "__main__":
    main()
