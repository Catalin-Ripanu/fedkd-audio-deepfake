"""Shared plumbing for the experiment scripts."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import torch
from omegaconf import OmegaConf

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from fedkd_add.data import (  # noqa: E402
    AudioSpoofDataset,
    FeatureExtractor,
    PrecomputedFeatureDataset,
    read_manifest,
)
from fedkd_add.models import create_model  # noqa: E402


def load_config(argv=None) -> OmegaConf:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "-c", "--config", action="append", default=[],
        help="extra config overlay(s) merged over configs/default.yaml",
    )
    parser.add_argument("overrides", nargs="*", help="dotlist overrides key=value")
    args = parser.parse_args(argv)

    cfg = OmegaConf.load(REPO_ROOT / "configs" / "default.yaml")
    for overlay in args.config:
        cfg = OmegaConf.merge(cfg, OmegaConf.load(overlay))
    if args.overrides:
        cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(args.overrides))
    if cfg.device == "cuda" and not torch.cuda.is_available():
        cfg.device = "cpu"
    return cfg


def build_feature_extractor(cfg) -> FeatureExtractor:
    f = cfg.data.feature
    return FeatureExtractor(
        kind=f.kind,
        sample_rate=f.sample_rate,
        n_coeffs=f.n_coeffs,
        n_fft=f.n_fft,
        hop_length=f.hop_length,
        duration=f.duration,
        normalize=f.normalize,
    )


def build_dataset(cfg, manifest_path: str, split: str | None):
    df = read_manifest(str(REPO_ROOT / manifest_path), split=split)
    if cfg.data.features_dir:
        return PrecomputedFeatureDataset(df, str(REPO_ROOT / cfg.data.features_dir))
    return AudioSpoofDataset(df, build_feature_extractor(cfg), audio_root=cfg.data.audio_root)


def standard_loaders(cfg):
    """train/dev from ASVspoof, eval on ASVspoof-eval (in-domain) and full
    In-the-Wild (out-of-domain). Returns (train_ds, loaders_dict)."""
    from torch.utils.data import DataLoader

    train_ds = build_dataset(cfg, cfg.data.asvspoof_manifest, "train")
    dev_ds = build_dataset(cfg, cfg.data.asvspoof_manifest, "dev")
    eval_ds = build_dataset(cfg, cfg.data.asvspoof_manifest, "eval")
    itw_ds = build_dataset(cfg, cfg.data.itw_manifest, "eval")

    mk = lambda ds, bs, sh: DataLoader(
        ds, batch_size=bs, shuffle=sh, num_workers=cfg.data.num_workers,
        pin_memory=(cfg.device == "cuda"),
    )
    loaders = {
        "train": mk(train_ds, cfg.data.batch_size, True),
        "dev": mk(dev_ds, cfg.data.eval_batch_size, False),
        "in_domain": mk(eval_ds, cfg.data.eval_batch_size, False),
        "out_domain": mk(itw_ds, cfg.data.eval_batch_size, False),
    }
    return train_ds, loaders


def build_model_from_cfg(cfg, name: str | None = None):
    return create_model(
        name or cfg.model.name,
        num_classes=cfg.model.num_classes,
        pretrained=cfg.model.pretrained,
        in_channels=1,
        input_size=cfg.model.input_size,
    )


def out_dir(cfg) -> Path:
    d = REPO_ROOT / cfg.out_dir / cfg.exp_name
    d.mkdir(parents=True, exist_ok=True)
    return d


def save_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)
    print(f"wrote {path}")


def evaluate_and_package(model, loaders, cfg, tag: str | None = None) -> dict:
    """Evaluate on in-domain + out-of-domain; attach per-attack EER in-domain.

    ``tag`` prefixes the saved score files so runs sharing an exp_name don't
    overwrite each other's scores (day-1 wrote a single scores_<split>.npz
    per exp dir — only the last-finished run's raw scores survived).
    """
    import numpy as np

    from fedkd_add.engine import collect_scores
    from fedkd_add.metrics import bootstrap_ci, compute_metrics, per_group_eer

    results = {}
    for split in ("in_domain", "out_domain"):
        scores, labels = collect_scores(model, loaders[split], cfg.device)
        m = compute_metrics(scores, labels)
        point, lo, hi = bootstrap_ci(
            scores, labels, metric="eer", n_boot=int(cfg.eval.bootstrap), seed=cfg.seed
        )
        m["eer_ci95"] = [lo, hi]
        if split == "in_domain":
            df = read_manifest(str(REPO_ROOT / cfg.data.asvspoof_manifest), split="eval")
            m["per_attack_eer"] = per_group_eer(scores, labels, df["attack"].values)
        prefix = f"{tag}_" if tag else ""
        m["scores_file"] = f"{prefix}scores_{split}.npz"
        np.savez_compressed(
            out_dir(cfg) / m["scores_file"], scores=scores, labels=labels
        )
        results[split] = m
    return results
