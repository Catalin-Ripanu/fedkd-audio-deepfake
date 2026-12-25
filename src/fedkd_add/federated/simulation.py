"""Pure-PyTorch federated simulator.

Why not Flower? The dissertation used Flower + FedAvg; that is fine for
a demo, but for the paper we need (a) exact, auditable control over the
aggregation math (weighted FedAvg, FedProx, server momentum, per-client KD),
(b) deterministic seeding for mean+/-std over seeds, and (c) fast unit tests
without Ray. A serial 4-10 client simulation is standard practice and
numerically identical to a distributed run. The protocol below mirrors
McMahan et al. (2017).

Modes:
- ``fl``     : plain federated training (CE loss on each client).
- ``fl_kd``  : each client first trains (or receives) a frozen local teacher,
               then every round distills into the received global student
               (dissertation's Federated KD), optionally with per-sample
               confidence gating of the teacher (paper novelty).

Strategies: fedavg (sample-weighted), fedprox (client proximal term),
fedavgm (server momentum).
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, Subset

from ..engine import TrainConfig, collect_scores, train_model
from ..losses import KDLoss
from ..metrics import compute_metrics


@dataclass
class FedConfig:
    n_clients: int = 4
    rounds: int = 10
    local_epochs: int = 4
    strategy: str = "fedavg"          # fedavg | fedprox | fedavgm
    fedprox_mu: float = 0.01
    server_momentum: float = 0.9      # for fedavgm
    # DP-INSPIRED knobs (T13): 0 disables. dp_clip = max L2 norm of each
    # client's parameter delta. dp_sigma = NOISE-TO-CLIP RATIO at the vector
    # level: per-element std = dp_sigma * dp_clip / sqrt(#param elements), so
    # the noise vector's L2 norm ~= dp_sigma * dp_clip (sigma=1 -> noise as
    # large as a maximal clipped client update). The original semantics
    # (per-ELEMENT std = sigma*clip) put ~sqrt(23.5M)x too much noise on
    # ResNet-50 and destroyed training at sigma=0.01 (2026-07-12 post-mortem).
    # Applied to PARAMETERS only — noising BatchNorm running stats corrupts
    # them (same failure class as the FedAvgM bug). No epsilon is derived, so
    # the paper must say "DP-inspired", never claim a formal guarantee.
    dp_clip: float = 0.0
    dp_sigma: float = 0.0
    mode: str = "fl"                  # fl | fl_kd
    kd_temperature: float = 4.0
    kd_alpha: float = 0.5
    teacher_epochs: int = 20          # phase-1 local teacher training (fl_kd)
    batch_size: int = 32
    lr: float = 2e-4
    patience: int = 0                 # early stopping is off inside local rounds
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    num_workers: int = 4
    seed: int = 0
    max_batches: int | None = None    # smoke tests
    log_fn: object = None


@dataclass
class FedResult:
    round_metrics: list[dict] = field(default_factory=list)
    final_state: dict = field(default_factory=dict)
    client_sizes: list[int] = field(default_factory=list)
    communication_mb_per_round: float = 0.0


def _get_params(model: nn.Module) -> list[torch.Tensor]:
    return [p.detach().cpu().clone() for p in model.state_dict().values()]


def _set_params(model: nn.Module, params: list[torch.Tensor]) -> None:
    state = model.state_dict()
    for (k, _), p in zip(state.items(), params):
        state[k] = p.clone()
    model.load_state_dict(state)


def _weighted_average(
    updates: list[list[torch.Tensor]], weights: list[float]
) -> list[torch.Tensor]:
    total = float(sum(weights))
    agg = []
    for tensors in zip(*updates):
        stacked = torch.stack(
            [t.float() * (w / total) for t, w in zip(tensors, weights)]
        ).sum(dim=0)
        agg.append(stacked.to(tensors[0].dtype))
    return agg


def train_or_load_teachers(
    teacher_fn,
    client_loaders: list[DataLoader],
    cfg: FedConfig,
    cache_dir: str | Path | None = None,
) -> list[nn.Module]:
    """Phase-1 local teachers, with an optional filesystem cache.

    EXPERIMENT_PLAN risk register: phase-1 teachers dominate the FedKD (P0.5)
    cost, so runs that share an *identical* client partition (fed.partition_seed
    pinned across seeds) may reuse them. The cache key is the caller's
    responsibility: ``cache_dir`` must encode partition scheme + partition seed
    + teacher architecture/epochs, otherwise reuse is statistically invalid.
    """
    log = cfg.log_fn or (lambda s: None)
    teachers: list[nn.Module] = []
    for k, loader in enumerate(client_loaders):
        path = Path(cache_dir) / f"teacher_client{k}.pt" if cache_dir else None
        teacher = teacher_fn()
        if path is not None and path.exists():
            log(f"[fl_kd] loading cached teacher for client {k} from {path}")
            teacher.load_state_dict(
                torch.load(path, map_location="cpu", weights_only=True)
            )
        else:
            log(f"[fl_kd] training local teacher on client {k}")
            tcfg = TrainConfig(
                epochs=cfg.teacher_epochs,
                lr=cfg.lr,
                patience=0,
                device=cfg.device,
                max_batches=cfg.max_batches,
            )
            train_model(teacher, loader, None, tcfg)
            if path is not None:
                path.parent.mkdir(parents=True, exist_ok=True)
                torch.save(
                    {k_: v.cpu() for k_, v in teacher.state_dict().items()}, path
                )
                log(f"[fl_kd] cached teacher for client {k} at {path}")
        teacher.eval().cpu()
        teachers.append(teacher)
    return teachers


def run_federated(
    model_fn,
    client_datasets: list[Dataset],
    val_loader: DataLoader | None,
    test_loaders: dict[str, DataLoader],
    cfg: FedConfig,
    teacher_fn=None,
    pretrained_teachers: list[nn.Module] | None = None,
    teacher_cache_dir: str | Path | None = None,
) -> FedResult:
    """Simulate federated training.

    model_fn: () -> nn.Module (the global student architecture).
    client_datasets: one Dataset per client (use torch.utils.data.Subset).
    test_loaders: name -> DataLoader, evaluated after every round
                  (e.g. {"in_domain": ..., "out_domain": ...}).
    teacher_fn: () -> nn.Module for fl_kd local teachers (phase 1).
    pretrained_teachers: skip phase 1 by passing frozen local teachers.
    teacher_cache_dir: save/load phase-1 teachers here (see
                       train_or_load_teachers for the validity caveat).
    """
    log = cfg.log_fn or (lambda s: None)
    if cfg.dp_sigma > 0 and cfg.dp_clip <= 0:
        raise ValueError("dp_sigma > 0 requires dp_clip > 0 (noise std = dp_sigma * dp_clip)")
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)

    client_loaders = [
        DataLoader(
            ds,
            batch_size=cfg.batch_size,
            shuffle=True,
            num_workers=cfg.num_workers,
            drop_last=False,
        )
        for ds in client_datasets
    ]
    client_sizes = [len(ds) for ds in client_datasets]

    # ---- Phase 1 (fl_kd only): local frozen teachers -------------------
    teachers: list[nn.Module | None] = [None] * cfg.n_clients
    if cfg.mode == "fl_kd":
        if pretrained_teachers is not None:
            teachers = list(pretrained_teachers)
        else:
            if teacher_fn is None:
                raise ValueError("fl_kd requires teacher_fn or pretrained_teachers")
            teachers = train_or_load_teachers(
                teacher_fn, client_loaders, cfg, cache_dir=teacher_cache_dir
            )

    # ---- Phase 2: federated rounds --------------------------------------
    global_model = model_fn()
    global_params = _get_params(global_model)
    # state_dict interleaves buffers (BatchNorm running stats) with parameters;
    # FedProx's proximal term and FedAvgM's momentum apply to PARAMETERS only
    # (2026-07-12 P1.1 failure: positional zip against parameters() misaligned
    # on ResNet BN buffers, and momentum-extrapolated running_var went
    # negative -> NaN logits). Buffers always take the plain weighted average.
    state_keys = list(global_model.state_dict().keys())
    param_names = {name for name, _ in global_model.named_parameters()}
    n_params = sum(t.numel() for t in global_params)
    server_velocity = [torch.zeros_like(t, dtype=torch.float32) for t in global_params]
    result = FedResult(client_sizes=client_sizes)
    # up + down link per client per round, float32
    result.communication_mb_per_round = 2 * cfg.n_clients * n_params * 4 / 1e6

    kd = (
        KDLoss(temperature=cfg.kd_temperature, alpha=cfg.kd_alpha)
        if cfg.mode == "fl_kd"
        else None
    )

    for rnd in range(cfg.rounds):
        updates, weights = [], []
        for k, loader in enumerate(client_loaders):
            local = model_fn()
            _set_params(local, global_params)
            lcfg = TrainConfig(
                epochs=cfg.local_epochs,
                lr=cfg.lr,
                patience=0,
                device=cfg.device,
                fedprox_mu=cfg.fedprox_mu if cfg.strategy == "fedprox" else 0.0,
                max_batches=cfg.max_batches,
            )
            gparams = (
                {
                    key: t.to(cfg.device)
                    for key, t in zip(state_keys, global_params)
                    if key in param_names
                }
                if cfg.strategy == "fedprox"
                else None
            )
            if cfg.mode == "fl_kd":
                teacher = teachers[k]
                train_model(
                    local, loader, None, lcfg, teachers=[teacher], kd_loss=kd,
                    global_params=gparams,
                )
            else:
                train_model(local, loader, None, lcfg, global_params=gparams)
            updates.append(_get_params(local))
            weights.append(float(client_sizes[k]))
            local.cpu()

        if cfg.dp_clip > 0:
            norms = []
            for u in updates:
                sq = 0.0
                for i, key in enumerate(state_keys):
                    if key in param_names:
                        sq += float(((u[i].float() - global_params[i].float()) ** 2).sum())
                norm = sq**0.5
                norms.append(norm)
                scale = min(1.0, cfg.dp_clip / (norm + 1e-12))
                if scale < 1.0:
                    for i, key in enumerate(state_keys):
                        if key in param_names:
                            delta = (u[i].float() - global_params[i].float()) * scale
                            u[i] = (global_params[i].float() + delta).to(u[i].dtype)
            # norms logged so dp_clip can be chosen relative to real deltas
            log(f"[dp] round {rnd} client delta L2 norms: "
                + ", ".join(f"{n:.2f}" for n in norms) + f" (clip {cfg.dp_clip})")

        new_params = _weighted_average(updates, weights)

        if cfg.dp_sigma > 0:
            gen = torch.Generator().manual_seed(cfg.seed * 100003 + rnd)
            n_param_elems = sum(
                global_params[i].numel()
                for i, key in enumerate(state_keys) if key in param_names
            )
            std = cfg.dp_sigma * cfg.dp_clip / (n_param_elems**0.5)
            for i, key in enumerate(state_keys):
                if key in param_names:
                    noise = torch.randn(new_params[i].shape, generator=gen) * std
                    new_params[i] = (new_params[i].float() + noise).to(new_params[i].dtype)

        if cfg.strategy == "fedavgm":
            beta = cfg.server_momentum
            for i, (key, g, n) in enumerate(zip(state_keys, global_params, new_params)):
                if key not in param_names:
                    continue  # buffers keep the plain weighted average
                delta = g.float() - n.float()
                server_velocity[i] = beta * server_velocity[i] + delta
                new_params[i] = (g.float() - server_velocity[i]).to(g.dtype)

        global_params = new_params
        _set_params(global_model, global_params)

        entry = {"round": rnd}
        if val_loader is not None:
            # dev EER per round: hyperparameter choices (e.g. FedProx mu, P1.1)
            # must be made on ASVspoof dev, never on the eval sets (convention 4).
            # compute_metrics (not compute_eer) so a diverged round records NaN
            # instead of raising (2026-07-12 DP sigma=0.1 crash).
            scores, labels = collect_scores(global_model, val_loader, cfg.device)
            entry["dev"] = {"eer": compute_metrics(scores, labels)["eer"]}
        for name, loader in test_loaders.items():
            scores, labels = collect_scores(global_model, loader, cfg.device)
            m = compute_metrics(scores, labels)
            entry[name] = {
                "accuracy": m["accuracy"],
                "balanced_accuracy": m["balanced_accuracy"],
                "auroc": m["auroc"],
                "eer": m["eer"],
            }
        result.round_metrics.append(entry)
        log(f"[round {rnd}] " + str({k: v for k, v in entry.items() if k != 'round'}))

    result.final_state = {
        k: v.clone() for k, v in global_model.state_dict().items()
    }
    return result


def make_client_datasets(dataset: Dataset, parts: list[np.ndarray]) -> list[Dataset]:
    return [Subset(dataset, p.tolist()) for p in parts]
