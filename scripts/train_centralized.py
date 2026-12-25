"""Centralized baseline: train on ASVspoof-LA train, early-stop on dev EER,
evaluate in-domain (LA eval) and out-of-domain (full In-the-Wild).

    python scripts/train_centralized.py model.name=resnet18 seed=42 \
        exp_name=centralized_mfcc

Outputs under results/<exp_name>/:
    <model>_seed<seed>.json   metrics (both domains, per-attack EER, CI95)
    <model>_seed<seed>.pt     best checkpoint (selected on dev EER)
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch
from omegaconf import OmegaConf

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import (  # noqa: E402
    build_model_from_cfg,
    evaluate_and_package,
    load_config,
    out_dir,
    save_json,
    standard_loaders,
)

from fedkd_add.engine import TrainConfig, train_model  # noqa: E402
from fedkd_add.models import count_parameters  # noqa: E402
from fedkd_add.utils import seed_everything  # noqa: E402


def main() -> None:
    cfg = load_config()
    seed_everything(cfg.seed)
    train_ds, loaders = standard_loaders(cfg)
    model = build_model_from_cfg(cfg)

    class_weights = None
    if cfg.train.class_weighted:
        labels = train_ds.labels
        counts = torch.bincount(labels, minlength=2).float()
        class_weights = (counts.sum() / (2 * counts)).tolist()

    tcfg = TrainConfig(
        epochs=cfg.train.epochs,
        lr=cfg.train.lr,
        weight_decay=cfg.train.weight_decay,
        patience=cfg.train.patience,
        device=cfg.device,
        class_weights=class_weights,
        log_fn=print,
    )
    result = train_model(model, loaders["train"], loaders["dev"], tcfg)

    tag = f"{cfg.model.name}_seed{cfg.seed}"
    metrics = evaluate_and_package(model, loaders, cfg, tag=tag)
    payload = {
        "config": OmegaConf.to_container(cfg, resolve=True),
        "n_parameters": count_parameters(model),
        "best_val_eer": result.best_val_eer,
        "history": result.history,
        "metrics": {
            k: {kk: vv for kk, vv in v.items() if kk not in ("scores", "labels")}
            for k, v in metrics.items()
        },
    }
    save_json(out_dir(cfg) / f"{tag}.json", payload)
    torch.save(model.state_dict(), out_dir(cfg) / f"{tag}.pt")
    print("in-domain EER:", metrics["in_domain"]["eer"])
    print("out-of-domain EER:", metrics["out_domain"]["eer"])


if __name__ == "__main__":
    main()
