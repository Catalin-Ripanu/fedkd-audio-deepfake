"""FL rounds-vs-EER figure (TASKS T15, paper Sec. 5.3).

Two small multiples (in-domain, out-of-domain), one line per partition:
mean over seeds with a +/-1 std band. Okabe-Ito colorblind-safe colors in
fixed partition order, distinct markers as secondary encoding for print.

    python scripts/plot_rounds.py results/fl_r50 --out paper/figures/rounds_vs_eer.pdf
"""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]

# fixed identity -> color/marker assignment (never cycled/re-ranked)
PARTITION_STYLE = {
    "iid": ("#0072B2", "o", "-"),
    "dirichlet": ("#E69F00", "s", "--"),
    "by_speaker": ("#009E73", "^", "-."),
    "by_attack": ("#CC79A7", "D", ":"),
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("exp_dir", help="e.g. results/fl_r50")
    ap.add_argument("--out", default="paper/figures/rounds_vs_eer.pdf")
    args = ap.parse_args()

    curves: dict[str, dict[str, list]] = defaultdict(lambda: {"in_domain": [], "out_domain": []})
    for f in sorted(Path(args.exp_dir).glob("*.json")):
        data = json.load(open(f))
        rm = data.get("round_metrics")
        if not rm:
            continue
        part = re.search(r"_fl(?:_kd)?_(.+)_seed\d+$", f.stem).group(1)
        for split in ("in_domain", "out_domain"):
            curves[part][split].append([100 * r[split]["eer"] for r in rm])

    if not curves:
        raise SystemExit(f"no round_metrics found in {args.exp_dir}")

    fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.4), dpi=300, sharex=True)
    for ax, split, title in zip(axes, ("in_domain", "out_domain"),
                                ("ASVspoof-LA eval (in-domain)", "In-the-Wild (out-of-domain)")):
        for part in PARTITION_STYLE:
            if part not in curves:
                continue
            color, marker, ls = PARTITION_STYLE[part]
            arr = np.array(curves[part][split])  # [seeds, rounds]
            rounds = np.arange(1, arr.shape[1] + 1)
            mean, std = arr.mean(0), arr.std(0, ddof=1) if len(arr) > 1 else (arr.mean(0), np.zeros(arr.shape[1]))
            ax.fill_between(rounds, mean - std, mean + std, color=color, alpha=0.15, lw=0)
            ax.plot(rounds, mean, color=color, marker=marker, ls=ls, lw=1.6,
                    ms=4, markeredgewidth=0, label=part.replace("_", "-"))
        ax.set_title(title, fontsize=8)
        ax.set_xlabel("round", fontsize=8)
        ax.tick_params(labelsize=7)
        ax.grid(True, color="#dddddd", lw=0.5)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].set_ylabel("EER (%)", fontsize=8)
    axes[1].legend(fontsize=7, frameon=False, ncol=2)
    fig.tight_layout()

    out = REPO_ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    print(f"wrote {out} ({sorted(curves)} partitions)")


if __name__ == "__main__":
    main()
