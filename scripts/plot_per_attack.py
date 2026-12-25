"""Per-attack EER heatmap (TASKS T11, paper Fig. for Sec. Results).

Rows = experiment groups (mean over seeds), columns = LA-eval attacks
A07-A19. Sequential single-hue colormap + per-cell value annotations so the
figure survives grayscale printing (IEEE).

    python scripts/plot_per_attack.py results/centralized_mfcc results/kd_r50_to_r18 \
        --out paper/figures/per_attack.pdf
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from fedkd_add.metrics import per_group_eer  # noqa: E402


def _per_attack_from_npz(json_path: Path, data: dict) -> dict | None:
    """Federated JSONs carry no per-attack breakdown; compute it from the
    rescored `<tag>_scores_in_domain.npz` (T0.1/day-5). Score order equals
    manifest eval-split order (rescore uses shuffle=False loaders); the label
    column is cross-checked to catch any manifest/score mismatch."""
    npz = json_path.parent / f"{json_path.stem}_scores_in_domain.npz"
    if not npz.exists():
        return None
    manifest = REPO_ROOT / data["config"]["data"]["asvspoof_manifest"]
    if not manifest.exists():
        return None
    df = pd.read_csv(manifest)
    df = df[df["split"] == "eval"].reset_index(drop=True)
    z = np.load(npz)
    if len(z["labels"]) != len(df) or (z["labels"] != df["label"].values).any():
        print(f"WARNING {json_path.stem}: scores do not align with manifest, skipping")
        return None
    return per_group_eer(z["scores"], z["labels"], df["attack"].values)


def collect(paths: list[str]) -> dict[tuple[str, str], list[dict]]:
    groups: dict = defaultdict(list)
    for p in paths:
        for f in sorted(Path(p).glob("*.json")):
            data = json.load(open(f))
            per_attack = data.get("metrics", {}).get("in_domain", {}).get("per_attack_eer")
            if not per_attack:
                per_attack = _per_attack_from_npz(f, data)
            if not per_attack:
                continue
            tag = re.sub(r"_seed\d+$", "", f.stem)
            groups[(Path(p).name, tag)].append(per_attack)
    return groups


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+", help="results/<exp> dirs with per_attack_eer")
    ap.add_argument("--out", default="paper/figures/per_attack.pdf")
    args = ap.parse_args()

    groups = collect(args.dirs)
    if not groups:
        raise SystemExit("no per_attack_eer found in the given dirs")

    attacks = sorted({a for runs in groups.values() for r in runs for a in r})
    labels = [f"{exp}" if tag in exp else f"{exp}:{tag}" for exp, tag in groups]
    mat = np.array([
        [100 * np.mean([r[a] for r in runs if a in r]) for a in attacks]
        for runs in groups.values()
    ])

    fig_h = 0.42 * len(labels) + 1.1
    fig, ax = plt.subplots(figsize=(7.16, fig_h), dpi=300)
    im = ax.imshow(mat, cmap="Blues", aspect="auto", vmin=0)
    ax.set_xticks(range(len(attacks)), attacks, fontsize=7)
    ax.set_yticks(range(len(labels)), labels, fontsize=7)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    thresh = 0.6 * mat.max()
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            ax.text(j, i, f"{mat[i, j]:.0f}", ha="center", va="center", fontsize=6,
                    color="white" if mat[i, j] > thresh else "#1a1a2e")
    cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01)
    cb.set_label("EER (%)", fontsize=7)
    cb.ax.tick_params(labelsize=6)
    fig.tight_layout()

    out = REPO_ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    print(f"wrote {out} ({len(labels)} rows x {len(attacks)} attacks)")


if __name__ == "__main__":
    main()
