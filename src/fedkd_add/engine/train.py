"""Generic training loop, shared by centralized, KD and federated runs.

Design notes (vs. the dissertation setup):
- Optimizer parity: Adam, lr 2e-4, batch 32, up to 20 epochs.
- Early stopping monitors validation EER (the paper's primary metric),
  not validation loss.
- Optional class-weighted CE for the label imbalance.
- Optional FedProx proximal term (mu/2 * ||w - w_global||^2), used by the
  federated simulator under non-IID partitions.
- Supports plain CE, single-teacher KD and multi-teacher KD via the same
  entry point, so unit tests cover every mode cheaply.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from ..losses import KDLoss, MultiTeacherKDLoss
from .evaluate import collect_scores
from ..metrics import compute_eer


@dataclass
class TrainConfig:
    epochs: int = 20
    lr: float = 2e-4
    weight_decay: float = 0.0
    patience: int = 3          # early stopping on val EER; <=0 disables
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    class_weights: list[float] | None = None
    fedprox_mu: float = 0.0
    max_batches: int | None = None  # for smoke tests
    log_fn: object = None  # callable(str) or None


@dataclass
class TrainResult:
    best_state: dict = field(default_factory=dict)
    best_val_eer: float = float("inf")
    history: list[dict] = field(default_factory=list)


def _proximal_term(model: nn.Module, global_params: dict[str, torch.Tensor]) -> torch.Tensor:
    """FedProx proximal distance over PARAMETERS, matched by name.

    global_params must be keyed by parameter name: a positional zip against
    state_dict values misaligns on models with buffers (BatchNorm running
    stats) — that crashed every ResNet FedProx run on 2026-07-12.
    """
    prox = torch.tensor(0.0, device=next(model.parameters()).device)
    for name, p in model.named_parameters():
        g = global_params[name]
        prox = prox + torch.sum((p - g.to(p.device)) ** 2)
    return prox


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader | None,
    cfg: TrainConfig,
    teachers: list[nn.Module] | None = None,
    kd_loss: KDLoss | MultiTeacherKDLoss | None = None,
    global_params: dict[str, torch.Tensor] | None = None,
) -> TrainResult:
    device = cfg.device
    model.to(device)
    if teachers:
        for t in teachers:
            t.eval()
            t.to(device)
            for p in t.parameters():
                p.requires_grad_(False)

    weights = (
        torch.tensor(cfg.class_weights, dtype=torch.float32, device=device)
        if cfg.class_weights
        else None
    )
    ce = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay
    )

    result = TrainResult(best_state=copy.deepcopy(model.state_dict()))
    epochs_no_improve = 0

    for epoch in range(cfg.epochs):
        model.train()
        epoch_loss, n_batches = 0.0, 0
        for b, (x, y) in enumerate(train_loader):
            if cfg.max_batches is not None and b >= cfg.max_batches:
                break
            x = x.to(device, non_blocking=True)
            y = torch.as_tensor(y, device=device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x)

            if kd_loss is not None and teachers:
                with torch.no_grad():
                    t_logits = [t(x) for t in teachers]
                if isinstance(kd_loss, MultiTeacherKDLoss):
                    loss = kd_loss(logits, t_logits, y)
                else:
                    loss = kd_loss(logits, t_logits[0], y)
            else:
                loss = ce(logits, y)

            if cfg.fedprox_mu > 0 and global_params is not None:
                loss = loss + (cfg.fedprox_mu / 2.0) * _proximal_term(model, global_params)

            loss.backward()
            optimizer.step()
            epoch_loss += float(loss.detach())
            n_batches += 1

        entry = {"epoch": epoch, "train_loss": epoch_loss / max(n_batches, 1)}

        if val_loader is not None:
            scores, labels = collect_scores(model, val_loader, device)
            val_eer, _ = compute_eer(scores, labels)
            entry["val_eer"] = val_eer
            if val_eer < result.best_val_eer - 1e-6:
                result.best_val_eer = val_eer
                result.best_state = copy.deepcopy(
                    {k: v.detach().cpu() for k, v in model.state_dict().items()}
                )
                epochs_no_improve = 0
            else:
                epochs_no_improve += 1
        else:
            result.best_state = copy.deepcopy(
                {k: v.detach().cpu() for k, v in model.state_dict().items()}
            )

        result.history.append(entry)
        if cfg.log_fn:
            cfg.log_fn(str(entry))
        if cfg.patience > 0 and epochs_no_improve >= cfg.patience:
            break

    model.load_state_dict(result.best_state)
    return result
