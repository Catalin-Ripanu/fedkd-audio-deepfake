"""Class-contrast maps per front-end: WHERE (coefficient x time) the classes
differ, in-domain vs out-of-domain.

Supports the T9 front-end finding mechanistically: LFCC's class contrast on
LA (huge, concentrated) collapses/relocates on ITW — the corpus-artifact
signature — while log-mel's contrast is more stable across domains. Pure
data figure (no model): means are computed from the precomputed feature
cache over a stratified sample, |mean(bona) - mean(spoof)| per dataset.
Sequential single-hue colormap, one shared scale PER FRONT-END row so the
two domains are directly comparable (scales differ across front-ends by
construction and are labeled).

    python scripts/plot_feature_shift.py --front-ends mfcc lfcc logmel \
        --n 1500 --out paper/figures/feature_shift.pdf
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import REPO_ROOT  # noqa: E402
from fig_style import PAGE_W, MUTED, apply_ieee_style, save  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402

DATASETS = [
    ("LA eval (in-domain)", "data/manifests/asvspoof_la.csv", "eval"),
    ("In-the-Wild (OOD)", "data/manifests/in_the_wild.csv", "eval"),
]


def group_mean(feature_dir: Path, manifest: str, split: str, label: int,
               n: int, rng: np.random.Generator) -> np.ndarray:
    df = pd.read_csv(REPO_ROOT / manifest)
    df = df[(df["split"] == split) & (df["label"] == label)]
    index = pd.read_csv(feature_dir / "index.csv")
    merged = df.merge(index, on="path", how="inner")
    if len(merged) == 0:
        raise SystemExit(f"no cached features for {manifest} in {feature_dir}")
    take = merged.sample(n=min(n, len(merged)), random_state=int(rng.integers(1 << 31)))
    acc = None
    for f in take["feature_file"]:
        t = torch.load(feature_dir / f, map_location="cpu", weights_only=True).float()
        acc = t if acc is None else acc + t
    return (acc / len(take)).squeeze(0).numpy()  # [F, T]


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--front-ends", nargs="+", default=["mfcc", "lfcc", "logmel"])
    ap.add_argument("--cache-root", default="features_cache")
    ap.add_argument("--n", type=int, default=1500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="paper/figures/feature_shift.pdf")
    ap.add_argument("--annotate", action="store_true",
                    help="mark the onset artifact on the first cepstral panel "
                         "(paper figure)")
    args = ap.parse_args(argv)

    apply_ieee_style()
    n_fe = len(args.front_ends)
    fig, axes = plt.subplots(
        n_fe, 2, figsize=(PAGE_W * 0.62, 1.05 * n_fe + 0.4), dpi=300
    )
    axes = np.atleast_2d(axes)

    for i, fe in enumerate(args.front_ends):
        fdir = REPO_ROOT / args.cache_root / fe
        rng = np.random.default_rng(args.seed)  # same draw per front-end row
        contrasts = []
        for _, manifest, split in DATASETS:
            mb = group_mean(fdir, manifest, split, 0, args.n, rng)
            ms = group_mean(fdir, manifest, split, 1, args.n, rng)
            contrasts.append(np.abs(mb - ms))
        vmax = max(c.max() for c in contrasts)
        for j, c in enumerate(contrasts):
            ax = axes[i, j]
            im = ax.imshow(c, aspect="auto", origin="lower", cmap="Blues",
                           vmin=0, vmax=vmax, interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            if i == 0:
                ax.set_title(DATASETS[j][0])
            if j == 0:
                ax.set_ylabel(fe.upper() if fe != "logmel" else "log-mel",
                              fontsize=6.5)
        cb = fig.colorbar(im, ax=axes[i, :].tolist(), fraction=0.03, pad=0.015)
        cb.set_label("|Δ class mean|", fontsize=5.5)
        cb.ax.tick_params(labelsize=5)
    if args.annotate:
        axes[0, 0].annotate("onset artifact\n(lowest coefficients)",
                            xy=(0.05, 0.07), xytext=(0.32, 0.42),
                            xycoords="axes fraction", fontsize=5.5,
                            color="#1a1a2e",
                            arrowprops=dict(arrowstyle="->", lw=0.6,
                                            shrinkA=1, shrinkB=1,
                                            color="#1a1a2e"))
        axes[len(args.front_ends) - 1, 1].annotate(
            "contrast partially\nsurvives the shift",
            xy=(0.55, 0.5), xytext=(0.08, 0.72), xycoords="axes fraction",
            fontsize=5.5, color="#1a1a2e",
            arrowprops=dict(arrowstyle="->", lw=0.6, shrinkA=1, shrinkB=1,
                            color="#1a1a2e"))
    fig.text(0.5, 0.015, "time frames -> (rows: coefficients / bands)",
             ha="center", fontsize=6, color=MUTED)
    save(fig, REPO_ROOT / args.out)


if __name__ == "__main__":
    main()
