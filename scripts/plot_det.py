"""DET curves (the anti-spoofing community's standard operating-curve view).

One panel per split, <= 5 methods, probit axes, EER diagonal reference.
Scores pooled across seeds per method (stated in the caption). Colors follow
the method-family palette; linestyles differ per curve so the figure reads
in grayscale; curves are direct-labeled at their EER point.

    python scripts/plot_det.py \
        "Centralized R18=centralized_mfcc/resnet18_seed*=centralized" \
        "ViT->R50 KD=kd_vit_to_r50/resnet50_seed*=kd" \
        "FL R50 (attack)=fl_r50/resnet50_fl_by_attack_seed*=fl" \
        "FedKD R18 (attack)=flkd_r18/resnet18_fl_kd_by_attack_seed*=fedkd" \
        --split out_domain --out paper/figures/det_ood.pdf
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from scipy.stats import norm
from sklearn.metrics import roc_curve

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import REPO_ROOT  # noqa: E402
from fig_style import (  # noqa: E402
    CHANCE, COLUMN_W, FAMILY_COLORS, FAMILY_LINESTYLES, apply_ieee_style, save,
)
from plot_score_distributions import pooled_scores  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402

from fedkd_add.metrics import compute_eer  # noqa: E402

TICKS = np.array([0.001, 0.005, 0.02, 0.05, 0.10, 0.20, 0.40, 0.60, 0.80])


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", help='"Label=exp/tag_glob=family"')
    ap.add_argument("--split", default="out_domain", choices=("in_domain", "out_domain"))
    ap.add_argument("--out", default="paper/figures/det_ood.pdf")
    args = ap.parse_args(argv)
    if len(args.runs) > 5:
        raise SystemExit("max 5 curves — a DET with more is unreadable")

    apply_ieee_style()
    fig, ax = plt.subplots(figsize=(COLUMN_W, COLUMN_W * 0.9), dpi=300)

    lo, hi = norm.ppf(TICKS[0]), norm.ppf(TICKS[-1])
    ax.plot([lo, hi], [lo, hi], color=CHANCE, lw=0.6, ls=":", zorder=1,
            label="EER diagonal (FPR = FNR)")

    # linestyles cycle by position (not by family): two same-family curves
    # must remain distinguishable in grayscale (supervisor feedback 2026-07)
    linestyles = ["-", (0, (4, 1.5)), (0, (1, 1)), (0, (4, 1.5, 1, 1.5)), (0, (2, 1))]
    for i, spec in enumerate(args.runs):
        label, path, family = spec.split("=")
        scores, labels = pooled_scores(path, args.split)
        fpr, tpr, _ = roc_curve(labels, scores, pos_label=1)
        fnr = 1 - tpr
        keep = (fpr > 0) & (fnr > 0)
        x, y = norm.ppf(fpr[keep]), norm.ppf(fnr[keep])
        eer, _ = compute_eer(scores, labels)
        color = FAMILY_COLORS[family]
        ax.plot(x, y, color=color, ls=linestyles[i % len(linestyles)], lw=1.3,
                label=f"{label} ({100*eer:.1f}%)", zorder=3)
        ax.plot(norm.ppf(eer), norm.ppf(eer), marker="o", ms=3.5, mfc="white",
                mec=color, mew=1.0, zorder=4)

    tick_pos = norm.ppf(TICKS)
    tick_lab = [f"{100*t:g}" for t in TICKS]
    ax.set_xticks(tick_pos, tick_lab)
    ax.set_yticks(tick_pos, tick_lab)
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel("False positive rate (%)")
    ax.set_ylabel("False negative rate (%)")
    ax.grid(True, which="major", lw=0.4, alpha=0.6)
    ax.legend(frameon=False, loc="lower left", handlelength=2.2,
              title="method (EER); circles mark each EER point",
              title_fontsize=6, alignment="left")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    save(fig, REPO_ROOT / args.out)


if __name__ == "__main__":
    main()
