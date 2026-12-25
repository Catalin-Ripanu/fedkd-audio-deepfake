"""Knowledge distillation (single- or multi-teacher, incl. adaptive weighting).

Single teacher (dissertation parity):
    python scripts/train_kd.py exp_name=kd_r50_to_r18 model.name=resnet18 \
        kd.teacher_models=[resnet50] \
        kd.teacher_ckpts=[results/centralized/resnet50_seed42.pt]

Multi-teacher with per-sample entropy weighting (paper contribution):
    python scripts/train_kd.py exp_name=mtkd_entropy model.name=resnet18 \
        kd.aggregation=entropy \
        kd.teacher_models=[resnet18,resnet50,vit_b_16] \
        kd.teacher_ckpts=[...,...,...]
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
    evaluate_and_package,
    load_config,
    out_dir,
    save_json,
    standard_loaders,
)

from fedkd_add.engine import TrainConfig, train_model  # noqa: E402
from fedkd_add.losses import KDLoss, MultiTeacherKDLoss  # noqa: E402
from fedkd_add.utils import seed_everything  # noqa: E402


def load_teachers(cfg):
    names = list(cfg.kd.teacher_models)
    ckpts = list(cfg.kd.teacher_ckpts)
    if not names or len(names) != len(ckpts):
        raise SystemExit("kd.teacher_models and kd.teacher_ckpts must be non-empty, same length")
    teachers = []
    for name, ckpt in zip(names, ckpts):
        t = build_model_from_cfg(cfg, name=name)
        state = torch.load(str(REPO_ROOT / ckpt), map_location="cpu", weights_only=True)
        t.load_state_dict(state)
        t.eval()
        teachers.append(t)
    return teachers


def main() -> None:
    cfg = load_config()
    seed_everything(cfg.seed)
    _, loaders = standard_loaders(cfg)
    student = build_model_from_cfg(cfg)
    teachers = load_teachers(cfg)

    if len(teachers) == 1:
        kd = KDLoss(temperature=cfg.kd.temperature, alpha=cfg.kd.alpha)
    else:
        kd = MultiTeacherKDLoss(
            temperature=cfg.kd.temperature,
            alpha=cfg.kd.alpha,
            aggregation=cfg.kd.aggregation,
            teacher_weights=list(cfg.kd.get("teacher_weights", [])) or None,
            weight_temperature=cfg.kd.weight_temperature,
        )

    tcfg = TrainConfig(
        epochs=cfg.train.epochs,
        lr=cfg.train.lr,
        patience=cfg.train.patience,
        device=cfg.device,
        log_fn=print,
    )
    result = train_model(
        student, loaders["train"], loaders["dev"], tcfg, teachers=teachers, kd_loss=kd
    )

    tag = f"{cfg.model.name}_seed{cfg.seed}"
    metrics = evaluate_and_package(student, loaders, cfg, tag=tag)
    save_json(
        out_dir(cfg) / f"{tag}.json",
        {
            "config": OmegaConf.to_container(cfg, resolve=True),
            "best_val_eer": result.best_val_eer,
            "history": result.history,
            "metrics": {
                k: {kk: vv for kk, vv in v.items() if kk not in ("scores", "labels")}
                for k, v in metrics.items()
            },
        },
    )
    torch.save(student.state_dict(), out_dir(cfg) / f"{tag}.pt")
    print("in-domain EER:", metrics["in_domain"]["eer"])
    print("out-of-domain EER:", metrics["out_domain"]["eer"])


if __name__ == "__main__":
    main()
