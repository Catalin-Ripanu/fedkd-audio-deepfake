"""Federated experiments (plain FL and Federated KD).

Plain FL, non-IID by attack system (paper's realistic heterogeneity):
    python scripts/run_federated.py exp_name=fl_attack \
        fed.partition=by_attack model.name=resnet50

Federated KD (frozen local ResNet-50 teachers -> global ResNet-18 student):
    python scripts/run_federated.py exp_name=flkd \
        fed.mode=fl_kd fed.teacher_model=resnet50 model.name=resnet18

FedProx under Dirichlet(0.1):
    python scripts/run_federated.py exp_name=fl_prox \
        fed.strategy=fedprox fed.fedprox_mu=0.01 fed.partition=dirichlet fed.alpha=0.1
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch
from omegaconf import OmegaConf

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import (  # noqa: E402
    REPO_ROOT,
    build_model_from_cfg,
    load_config,
    out_dir,
    save_json,
    standard_loaders,
)

from fedkd_add.data import read_manifest, make_partition  # noqa: E402
from fedkd_add.federated import FedConfig, make_client_datasets, run_federated  # noqa: E402
from fedkd_add.utils import seed_everything  # noqa: E402


def main() -> None:
    cfg = load_config()
    if cfg.fed.mode not in {"fl", "fl_kd"}:
        raise ValueError(f"Unknown fed.mode {cfg.fed.mode!r}; expected 'fl' or 'fl_kd'")
    if cfg.fed.strategy not in {"fedavg", "fedprox", "fedavgm"}:
        raise ValueError(f"Unknown fed.strategy {cfg.fed.strategy!r}; expected 'fedavg', 'fedprox', or 'fedavgm'")
    seed_everything(cfg.seed)
    train_ds, loaders = standard_loaders(cfg)

    train_df = read_manifest(str(REPO_ROOT / cfg.data.asvspoof_manifest), split="train")
    # fed.partition_seed pins the client split across seeds so cached fl_kd
    # teachers stay consistent with the data each client actually holds.
    partition_seed = (
        cfg.fed.partition_seed if cfg.fed.partition_seed is not None else cfg.seed
    )
    parts = make_partition(
        train_df, cfg.fed.partition, cfg.fed.n_clients, seed=partition_seed,
        alpha=cfg.fed.alpha,
    )
    client_datasets = make_client_datasets(train_ds, parts)
    print("client sizes:", [len(d) for d in client_datasets])

    teacher_cache_dir = None
    if cfg.fed.mode == "fl_kd" and cfg.fed.teacher_cache:
        if cfg.fed.partition_seed is None:
            raise SystemExit(
                "fed.teacher_cache requires fed.partition_seed: cached teachers "
                "are only valid for the exact client partition they were trained on"
            )
        teacher_cache_dir = REPO_ROOT / cfg.fed.teacher_cache

    fcfg = FedConfig(
        n_clients=cfg.fed.n_clients,
        rounds=cfg.fed.rounds,
        local_epochs=cfg.fed.local_epochs,
        strategy=cfg.fed.strategy,
        fedprox_mu=cfg.fed.fedprox_mu,
        server_momentum=cfg.fed.server_momentum,
        dp_clip=cfg.fed.dp_clip,
        dp_sigma=cfg.fed.dp_sigma,
        mode=cfg.fed.mode,
        kd_temperature=cfg.kd.temperature,
        kd_alpha=cfg.kd.alpha,
        teacher_epochs=cfg.fed.teacher_epochs,
        batch_size=cfg.data.batch_size,
        lr=cfg.train.lr,
        device=cfg.device,
        num_workers=cfg.data.num_workers,
        seed=cfg.seed,
        log_fn=print,
    )
    result = run_federated(
        model_fn=lambda: build_model_from_cfg(cfg),
        client_datasets=client_datasets,
        val_loader=loaders["dev"],
        test_loaders={"in_domain": loaders["in_domain"], "out_domain": loaders["out_domain"]},
        cfg=fcfg,
        teacher_fn=(lambda: build_model_from_cfg(cfg, name=cfg.fed.teacher_model))
        if cfg.fed.mode == "fl_kd"
        else None,
        teacher_cache_dir=teacher_cache_dir,
    )

    tag = f"{cfg.model.name}_{cfg.fed.mode}_{cfg.fed.partition}_seed{cfg.seed}"
    save_json(
        out_dir(cfg) / f"{tag}.json",
        {
            "config": OmegaConf.to_container(cfg, resolve=True),
            "partition_seed": int(partition_seed),
            "teacher_cache": str(cfg.fed.teacher_cache) if teacher_cache_dir else None,
            "client_sizes": result.client_sizes,
            "communication_mb_per_round": result.communication_mb_per_round,
            "round_metrics": result.round_metrics,
            "final": result.round_metrics[-1] if result.round_metrics else None,
        },
    )
    torch.save(result.final_state, out_dir(cfg) / f"{tag}.pt")
    if result.round_metrics:
        last = result.round_metrics[-1]
        print("final in-domain EER:", last["in_domain"]["eer"])
        print("final out-of-domain EER:", last["out_domain"]["eer"])


if __name__ == "__main__":
    main()
