"""Forest plot: the whole study on one axis (candidate Fig. 1 / results summary).

One row per method: seed dots + mean +- std whisker, OOD EER on In-the-Wild.
Marker shape encodes whether audio stays on clients (filled circle = federated,
open square = centralized training) so the trade-off is visible without
reading the text; color encodes method family; the 50% chance line anchors
"worse than random". Reuses aggregate_results.collect so the figure can never
disagree with the tables (same selection rule via --select-round).

    python scripts/plot_summary_forest.py results/centralized_mfcc \
        results/centralized_logmel results/kd_vit_to_r50 results/mtkd_entropy \
        results/fl_r50 results/fl_prox_mu0.001 results/flkd_r18 \
        --select-round dev --out paper/figures/summary_forest.pdf
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import REPO_ROOT  # noqa: E402
from aggregate_results import collect  # noqa: E402
from fig_style import (  # noqa: E402
    CHANCE, FAMILY_COLORS, INK, MUTED, PAGE_W, apply_ieee_style, family_of, save,
)

import matplotlib.pyplot as plt  # noqa: E402

FE_NAMES = {"mfcc": "MFCC", "lfcc": "LFCC", "logmel": "log-mel"}
MODEL_ABBR = {"resnet18": "R18", "resnet50": "R50", "vit": "ViT"}
PART_ABBR = {"by_attack": "attack", "by_speaker": "speaker",
             "dirichlet": "Dirichlet", "iid": "IID"}


def row_label(exp: str, tag: str) -> str:
    model = MODEL_ABBR.get(tag.split("_")[0], tag.split("_")[0])
    part = next((PART_ABBR[p] for p in PART_ABBR if p in tag), "")
    fe = " log-mel" if exp.endswith("_logmel") and not exp.startswith("centralized") else ""
    if exp.startswith("centralized_"):
        return f"Centralized {model} ({FE_NAMES.get(exp.split('_')[1], exp.split('_')[1])})"
    if exp.startswith("kd_"):
        pair = (exp[3:].replace("_to_", "→").replace("vit", "ViT")
                .replace("r50", "R50").replace("r18", "R18"))
        return f"KD {pair}"
    if exp.startswith("mtkd_"):
        return f"MT-KD {exp[5:]} [{model}]"
    if exp.startswith("fl_prox"):
        return f"FedProx μ={exp.split('mu')[1]} ({part}) [{model}]"
    if exp.startswith("fl_avgm"):
        return f"FedAvgM ({part}) [{model}]"
    if exp.startswith("flkd"):
        return f"FedKD{fe} ({part}) [{model}]"
    if exp.startswith("dp_"):
        return f"Clip/noise {exp[3:].replace('_', ' ')} ({part}) [{model}]"
    if exp.startswith("fl_"):
        return f"FL{fe} ({part}) [{model}]"
    return f"{exp} [{model}]"


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--split", default="out_domain", choices=("in_domain", "out_domain"))
    ap.add_argument("--select-round", choices=("final", "dev"), default="dev")
    ap.add_argument("--min-seeds", type=int, default=2,
                    help="hide n=1 rows by default (single-seed = trend only)")
    ap.add_argument("--out", default="paper/figures/summary_forest.pdf")
    args = ap.parse_args(argv)

    groups = collect(args.dirs, select_round=args.select_round)
    rows = []
    for (exp, tag), runs in groups.items():
        vals = 100 * np.array(
            [r[args.split]["eer"] for r in runs if args.split in r]
        )
        if len(vals) < args.min_seeds:
            continue
        fam = family_of(exp)
        federated = fam in ("fl", "fedkd", "dp")
        rows.append((row_label(exp, tag), vals, fam, federated))
    if not rows:
        raise SystemExit("nothing to plot")
    rows.sort(key=lambda r: r[1].mean(), reverse=True)  # best (lowest) at bottom

    apply_ieee_style()
    fig_h = 0.24 * len(rows) + 0.9
    fig, ax = plt.subplots(figsize=(PAGE_W * 0.72, fig_h), dpi=300)
    ax.axvline(50, color=CHANCE, lw=0.8, ls="--", zorder=1)
    ax.text(50, len(rows) - 0.3, " chance", color=CHANCE, fontsize=6, va="bottom")

    for i, (label, vals, fam, federated) in enumerate(rows):
        c = FAMILY_COLORS[fam]
        mean, std = vals.mean(), (vals.std(ddof=1) if len(vals) > 1 else 0.0)
        ax.plot([mean - std, mean + std], [i, i], color=c, lw=1.2, zorder=2)
        ax.plot(vals, np.full_like(vals, i), ls="none", marker="o", ms=2.2,
                mfc="none", mec=c, mew=0.6, alpha=0.85, zorder=3)
        if federated:
            ax.plot(mean, i, marker="o", ms=5, mfc=c, mec="white", mew=0.8, zorder=4)
        else:
            ax.plot(mean, i, marker="s", ms=4.6, mfc="white", mec=c, mew=1.2, zorder=4)
        ax.text(ax.get_xlim()[0], i, "", fontsize=6)

    ax.set_yticks(range(len(rows)), [r[0] for r in rows], fontsize=6)
    ax.set_xlabel(
        f"{'Out-of-domain (In-the-Wild)' if args.split == 'out_domain' else 'In-domain (LA eval)'}"
        f" EER (%) - lower is better"
    )
    ax.grid(axis="x", lw=0.4, alpha=0.6)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(axis="y", length=0)

    from matplotlib.lines import Line2D
    ax.legend(handles=[
        Line2D([], [], marker="o", ls="none", mfc=INK, mec="white", ms=5,
               label="federated (audio kept on clients)"),
        Line2D([], [], marker="s", ls="none", mfc="white", mec=INK, ms=4.6,
               label="centralized training"),
        Line2D([], [], marker="o", ls="none", mfc="none", mec=MUTED, ms=2.2,
               label="individual seeds"),
    ], frameon=False, loc="upper right", fontsize=5.5)
    note = "round selection: " + ("best dev EER" if args.select_round == "dev" else "final round")
    ax.set_title(f"mean ± std over seeds · {note}", fontsize=6, color=MUTED, loc="left")
    save(fig, REPO_ROOT / args.out)


if __name__ == "__main__":
    main()
