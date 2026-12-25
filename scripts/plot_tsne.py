"""Penultimate-feature t-SNE, ID vs OOD, one panel per method (GPU, minutes).

Fixes dissertation flaw A13: points are colored by TRUE class (bona-fide vs
spoof), never by K-Means cluster id; dataset is encoded by MARKER + FILL
(LA eval = small filled circles, ITW = open triangles) so the figure remains
readable in grayscale and under CVD. The informative pattern to look for:
for the centralized baseline, ITW bona-fide lands inside the spoof region
(the score-inversion mechanism, T14); FedKD separates it.

Honesty constraints baked in: shared fixed sampling seed, identical samples
across panels (same manifests, same stratified draw), standardize -> PCA(50)
-> t-SNE(perplexity 30, init=pca), stated in the caption. t-SNE is
illustrative; the quantitative claim lives in the tables.

    python scripts/plot_tsne.py \
        "Centralized R18=centralized_mfcc/resnet18_seed42" \
        "FL R50 (attack)=fl_r50/resnet50_fl_by_attack_seed42" \
        "FedKD R18 (attack)=flkd_r18/resnet18_fl_kd_by_attack_seed42" \
        --out paper/figures/tsne.pdf
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from omegaconf import OmegaConf
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import REPO_ROOT, build_dataset, build_model_from_cfg  # noqa: E402
from fig_style import CLASS_COLORS, MUTED, PAGE_W, apply_ieee_style, save  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402


def strip_head(model: nn.Module) -> nn.Module:
    net = model.backbone
    if hasattr(net, "fc"):          # resnets
        net.fc = nn.Identity()
    elif hasattr(net, "heads"):     # torchvision ViT
        net.heads = nn.Identity()
    else:
        raise ValueError("unknown backbone head")
    return model


def stratified_idx(labels: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    per = n // 2
    out = []
    for c in (0, 1):
        pool = np.where(labels == c)[0]
        out.append(rng.choice(pool, size=min(per, len(pool)), replace=False))
    return np.concatenate(out)


@torch.no_grad()
def extract(model, ds, idx, device, batch=256):
    model.eval().to(device)
    feats = []
    for start in range(0, len(idx), batch):
        chunk = idx[start : start + batch]
        x = torch.stack([ds[i][0] for i in chunk]).to(device)
        feats.append(model(x).cpu().float().numpy())
    return np.concatenate(feats)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", help='"Label=exp_dir/tag"')
    ap.add_argument("--n-per-dataset", type=int, default=1500)
    ap.add_argument("--perplexity", type=float, default=30)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default="paper/figures/tsne.pdf")
    args = ap.parse_args(argv)

    apply_ieee_style()
    fig, axes = plt.subplots(
        1, len(args.runs), figsize=(PAGE_W, PAGE_W / len(args.runs) * 0.95), dpi=300
    )
    axes = np.atleast_1d(axes)

    rng = np.random.default_rng(args.seed)
    sample_cache = None  # identical trials across panels

    for ax, spec in zip(axes, args.runs):
        label, run = spec.split("=", 1)
        json_path = REPO_ROOT / "results" / f"{run}.json"
        data = json.load(open(json_path))
        cfg = OmegaConf.create(data["config"])
        cfg.device = args.device

        ds_id = build_dataset(cfg, cfg.data.asvspoof_manifest, "eval")
        ds_ood = build_dataset(cfg, cfg.data.itw_manifest, "eval")
        if sample_cache is None:
            sample_cache = (
                stratified_idx(ds_id.labels.numpy(), args.n_per_dataset, rng),
                stratified_idx(ds_ood.labels.numpy(), args.n_per_dataset, rng),
            )
        idx_id, idx_ood = sample_cache

        model = strip_head(build_model_from_cfg(cfg))
        state = torch.load(json_path.with_suffix(".pt"), map_location="cpu",
                           weights_only=True)
        model.load_state_dict(state, strict=False)  # head weights dropped

        f_id = extract(model, ds_id, idx_id, args.device)
        f_ood = extract(model, ds_ood, idx_ood, args.device)
        X = np.concatenate([f_id, f_ood])
        X = (X - X.mean(0)) / (X.std(0) + 1e-8)
        X = PCA(n_components=min(50, X.shape[1]), random_state=args.seed).fit_transform(X)
        Z = TSNE(n_components=2, perplexity=args.perplexity, init="pca",
                 random_state=args.seed).fit_transform(X)

        y = np.concatenate([ds_id.labels.numpy()[idx_id], ds_ood.labels.numpy()[idx_ood]])
        is_ood = np.concatenate([np.zeros(len(idx_id), bool), np.ones(len(idx_ood), bool)])
        for cls, cname in ((0, "bona-fide"), (1, "spoof")):
            c = CLASS_COLORS[cname]
            m = (~is_ood) & (y == cls)
            ax.scatter(Z[m, 0], Z[m, 1], s=2.5, c=c, marker="o", lw=0,
                       alpha=0.5, rasterized=True)
            m = is_ood & (y == cls)
            ax.scatter(Z[m, 0], Z[m, 1], s=6, facecolors="none", edgecolors=c,
                       marker="^", lw=0.4, alpha=0.7, rasterized=True)
        ax.set_title(label)
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_color(MUTED)
            s.set_linewidth(0.5)

    fig.legend(handles=[
        Line2D([], [], marker="o", ls="none", ms=4, c=CLASS_COLORS["bona-fide"],
               label="LA bona-fide"),
        Line2D([], [], marker="o", ls="none", ms=4, c=CLASS_COLORS["spoof"],
               label="LA spoof"),
        Line2D([], [], marker="^", ls="none", ms=4.5, mfc="none",
               mec=CLASS_COLORS["bona-fide"], label="ITW bona-fide"),
        Line2D([], [], marker="^", ls="none", ms=4.5, mfc="none",
               mec=CLASS_COLORS["spoof"], label="ITW spoof"),
    ], ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.10), frameon=False)
    fig.tight_layout()
    save(fig, REPO_ROOT / args.out)


if __name__ == "__main__":
    main()
