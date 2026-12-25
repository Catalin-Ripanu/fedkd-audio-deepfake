"""Score-distribution panels (T14 figure): P(spoof) per class, ID vs OOD.

This is the mechanism figure for the paper's central discussion: in-domain
the two class distributions separate; out-of-domain the baseline either
INVERTS (bona-fide scored more spoof-like than spoofs) or COLLAPSES
(everything spoof), while attack-heterogeneous FL / FedKD restore the
ordering. Scores are POOLED ACROSS SEEDS (stated in the caption) so no
single lucky/unlucky seed is cherry-picked.

    python scripts/plot_score_distributions.py \
        "Centralized R18=centralized_mfcc/resnet18_seed*" \
        "FL R50 (attack)=fl_r50/resnet50_fl_by_attack_seed*" \
        "FedKD R18 (attack)=flkd_r18/resnet18_fl_kd_by_attack_seed*" \
        --out paper/figures/score_distributions.pdf
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import REPO_ROOT  # noqa: E402
from fig_style import (  # noqa: E402
    CLASS_COLORS, INK, MUTED, PAGE_W, SPOOF_HATCH, apply_ieee_style, save,
)

import matplotlib.pyplot as plt  # noqa: E402

from fedkd_add.metrics import compute_eer  # noqa: E402

SPLITS = [("in_domain", "In-domain (LA eval)"), ("out_domain", "Out-of-domain (ITW)")]


def pooled_scores(spec: str, split: str) -> tuple[np.ndarray, np.ndarray]:
    spec_path = REPO_ROOT / "results" / spec
    files = sorted(spec_path.parent.glob(f"{spec_path.name}_scores_{split}.npz"))
    if not files:
        raise SystemExit(f"no score files match results/{spec}_scores_{split}.npz "
                         "(run scripts/rescore_checkpoints.py first)")
    scores = np.concatenate([np.load(f)["scores"] for f in files])
    labels = np.concatenate([np.load(f)["labels"] for f in files])
    return scores, labels


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", help='"Label=exp_dir/tag_glob" (glob w/o _scores suffix)')
    ap.add_argument("--out", default="paper/figures/score_distributions.pdf")
    ap.add_argument("--bins", type=int, default=40)
    ap.add_argument("--callouts", action="store_true",
                    help="annotate the OOD failure/recovery modes on the first "
                         "and last columns (paper figure)")
    args = ap.parse_args(argv)

    apply_ieee_style()
    runs = [r.split("=", 1) for r in args.runs]
    fig, axes = plt.subplots(
        2, len(runs), figsize=(PAGE_W, 2.6), sharex=True, sharey="row", dpi=300
    )
    axes = np.atleast_2d(axes)
    if axes.shape != (2, len(runs)):
        axes = axes.reshape(2, len(runs))
    bins = np.linspace(0, 1, args.bins + 1)

    for j, (label, spec) in enumerate(runs):
        for i, (split, split_label) in enumerate(SPLITS):
            ax = axes[i, j]
            scores, labels = pooled_scores(spec, split)
            eer, _ = compute_eer(scores, labels)
            ax.hist(scores[labels == 0], bins=bins, density=True, alpha=0.75,
                    color=CLASS_COLORS["bona-fide"], label="bona-fide", lw=0)
            ax.hist(scores[labels == 1], bins=bins, density=True,
                    histtype="step", hatch=SPOOF_HATCH, lw=1.0,
                    edgecolor=CLASS_COLORS["spoof"], facecolor="none",
                    label="spoof")
            ax.text(0.03, 0.93, f"EER {100*eer:.1f}%", transform=ax.transAxes,
                    fontsize=6, color=INK, va="top")
            ax.set_yticks([])
            for side in ("top", "right", "left"):
                ax.spines[side].set_visible(False)
            if i == 0:
                ax.set_title(label)
            if i == 1:
                ax.set_xlabel("P(spoof)")
            if j == 0:
                ax.set_ylabel(split_label, fontsize=6.5, color=MUTED)
        axes[1, j].set_xlim(0, 1)

    if args.callouts:
        kw = dict(fontsize=5.5, color=INK,
                  arrowprops=dict(arrowstyle="->", lw=0.6, color=INK,
                                  shrinkA=1, shrinkB=1))
        axes[1, 0].annotate("bona fide wrongly\npushed toward spoof",
                            xy=(0.93, 0.55), xytext=(0.38, 0.58),
                            xycoords="axes fraction", **kw)
        axes[1, -1].annotate("bona-fide mode\nrecovered",
                             xy=(0.06, 0.5), xytext=(0.3, 0.55),
                             xycoords="axes fraction", **kw)

    handles, labels_ = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels_, ncol=2, loc="upper center",
               bbox_to_anchor=(0.5, 1.17), frameon=False,
               title="true class of the utterance", title_fontsize=6)
    fig.tight_layout()
    save(fig, REPO_ROOT / args.out)


if __name__ == "__main__":
    main()
