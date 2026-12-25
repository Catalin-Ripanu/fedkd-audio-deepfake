"""Federated simulator smoke tests: tiny models, 2 clients, 2 rounds, CPU."""

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from conftest import TinyCNN, make_synthetic_features
from fedkd_add.federated import FedConfig, make_client_datasets, run_federated
from fedkd_add.federated.simulation import _get_params, _weighted_average


def _setup(n=128, seed=0):
    X, y = make_synthetic_features(n, separation=3.0, seed=seed)
    full = TensorDataset(X, y)
    parts = [np.arange(0, n // 2), np.arange(n // 2, n)]
    clients = make_client_datasets(full, parts)
    Xt, yt = make_synthetic_features(64, separation=3.0, seed=seed + 1)
    test_loader = DataLoader(TensorDataset(Xt, yt), batch_size=32)
    return clients, test_loader


def _fed_cfg(**kw):
    base = dict(
        n_clients=2, rounds=2, local_epochs=1, batch_size=16, lr=1e-2,
        device="cpu", num_workers=0, seed=0,
    )
    base.update(kw)
    return FedConfig(**base)


def test_weighted_average_math():
    a = [torch.ones(2, 2)]
    b = [torch.zeros(2, 2)]
    avg = _weighted_average([a, b], weights=[3.0, 1.0])
    assert torch.allclose(avg[0], torch.full((2, 2), 0.75))


def test_plain_fl_improves_and_reports_metrics():
    clients, test_loader = _setup()
    cfg = _fed_cfg(rounds=3)
    result = run_federated(
        model_fn=TinyCNN, client_datasets=clients, val_loader=None,
        test_loaders={"test": test_loader}, cfg=cfg,
    )
    assert len(result.round_metrics) == 3
    for entry in result.round_metrics:
        assert 0.0 <= entry["test"]["eer"] <= 1.0
    assert result.round_metrics[-1]["test"]["eer"] < 0.25
    assert result.communication_mb_per_round > 0
    assert result.client_sizes == [64, 64]


def test_global_model_changes_across_rounds():
    clients, test_loader = _setup()
    cfg = _fed_cfg(rounds=1)
    model0 = TinyCNN()
    torch.manual_seed(cfg.seed)
    result = run_federated(
        model_fn=TinyCNN, client_datasets=clients, val_loader=None,
        test_loaders={"test": test_loader}, cfg=cfg,
    )
    p_init = _get_params(model0)
    p_final = list(result.final_state.values())
    assert any(not torch.allclose(a.float(), b.float()) for a, b in zip(p_init, p_final))


def test_fedprox_and_fedavgm_run():
    clients, test_loader = _setup(n=64)
    for strategy in ("fedprox", "fedavgm"):
        cfg = _fed_cfg(strategy=strategy, rounds=1)
        result = run_federated(
            model_fn=TinyCNN, client_datasets=clients, val_loader=None,
            test_loaders={"test": test_loader}, cfg=cfg,
        )
        assert len(result.round_metrics) == 1


def test_fl_kd_mode_with_local_teachers():
    clients, test_loader = _setup()
    cfg = _fed_cfg(mode="fl_kd", teacher_epochs=1, rounds=2)
    result = run_federated(
        model_fn=lambda: TinyCNN(width=4),
        client_datasets=clients,
        val_loader=None,
        test_loaders={"test": test_loader},
        cfg=cfg,
        teacher_fn=lambda: TinyCNN(width=16),
    )
    assert len(result.round_metrics) == 2
    assert result.round_metrics[-1]["test"]["eer"] <= 0.5


def test_fl_kd_requires_teacher():
    clients, test_loader = _setup(n=32)
    cfg = _fed_cfg(mode="fl_kd")
    try:
        run_federated(
            model_fn=TinyCNN, client_datasets=clients, val_loader=None,
            test_loaders={"test": test_loader}, cfg=cfg,
        )
        raised = False
    except ValueError:
        raised = True
    assert raised


def test_teacher_cache_saves_then_loads(tmp_path):
    """train_or_load_teachers: first call trains + writes one ckpt per client;
    second call must LOAD (proven by planting a known state dict in the cache
    and checking it comes back verbatim). Supports P0.5 teacher reuse across
    seeds with a pinned partition (EXPERIMENT_PLAN risk register)."""
    from fedkd_add.federated import train_or_load_teachers

    clients, _ = _setup(n=64)
    cfg = _fed_cfg(mode="fl_kd", teacher_epochs=1)
    loaders = [DataLoader(ds, batch_size=16, shuffle=False) for ds in clients]

    cache = tmp_path / "teachers"
    train_or_load_teachers(lambda: TinyCNN(width=4), loaders, cfg, cache_dir=cache)
    files = sorted(p.name for p in cache.iterdir())
    assert files == ["teacher_client0.pt", "teacher_client1.pt"]

    planted = TinyCNN(width=4)
    torch.save(planted.state_dict(), cache / "teacher_client0.pt")
    reloaded = train_or_load_teachers(
        lambda: TinyCNN(width=4), loaders, cfg, cache_dir=cache
    )
    for k, v in planted.state_dict().items():
        assert torch.equal(reloaded[0].state_dict()[k], v)


def test_fl_kd_with_teacher_cache_dir(tmp_path):
    """run_federated(fl_kd, teacher_cache_dir=...) runs end-to-end and
    populates the cache."""
    clients, test_loader = _setup(n=64)
    cfg = _fed_cfg(mode="fl_kd", teacher_epochs=1, rounds=1)
    result = run_federated(
        model_fn=lambda: TinyCNN(width=4),
        client_datasets=clients,
        val_loader=None,
        test_loaders={"test": test_loader},
        cfg=cfg,
        teacher_fn=lambda: TinyCNN(width=8),
        teacher_cache_dir=tmp_path / "tc",
    )
    assert len(result.round_metrics) == 1
    assert sorted(p.name for p in (tmp_path / "tc").iterdir()) == [
        "teacher_client0.pt",
        "teacher_client1.pt",
    ]


def test_val_loader_adds_dev_eer_to_round_metrics():
    clients, test_loader = _setup(n=64)
    Xv, yv = make_synthetic_features(32, separation=3.0, seed=7)
    val_loader = DataLoader(TensorDataset(Xv, yv), batch_size=16)
    cfg = _fed_cfg(rounds=1)
    result = run_federated(
        model_fn=TinyCNN, client_datasets=clients, val_loader=val_loader,
        test_loaders={"test": test_loader}, cfg=cfg,
    )
    assert "dev" in result.round_metrics[0]
    assert 0.0 <= result.round_metrics[0]["dev"]["eer"] <= 1.0


def test_dp_huge_clip_is_noop_and_tiny_clip_bounds_step():
    """T13: (a) a clip far above real delta norms must not change training at
    all; (b) with a tiny clip and no noise, the global parameter step per
    round is bounded by the clip (average of clipped deltas)."""
    clients, test_loader = _setup(n=64)

    def run(**dp):
        cfg = _fed_cfg(rounds=1, **dp)
        return run_federated(
            model_fn=TinyCNN, client_datasets=clients, val_loader=None,
            test_loaders={"test": test_loader}, cfg=cfg,
        )

    base = run()
    noop = run(dp_clip=1e9)
    for k in base.final_state:
        assert torch.equal(base.final_state[k], noop.final_state[k]), k

    clip = 1e-3
    clipped = run(dp_clip=clip)
    torch.manual_seed(0)
    init = TinyCNN()  # same init as inside run_federated (seeded identically)
    step_sq = 0.0
    for (name, p0) in init.named_parameters():
        step_sq += float((clipped.final_state[name].float() - p0.float()).pow(2).sum())
    assert step_sq**0.5 <= clip * 1.01


def test_dp_noise_perturbs_parameters_but_not_buffers():
    from conftest import TinyBNCNN

    clients, test_loader = _setup(n=64)

    def run(**dp):
        cfg = _fed_cfg(rounds=2, **dp)
        return run_federated(
            model_fn=TinyBNCNN, client_datasets=clients, val_loader=None,
            test_loaders={"test": test_loader}, cfg=cfg,
        )

    # sigma is a noise-to-clip RATIO: noise L2 ~= 0.5 * 1.0 here — mild
    quiet = run(dp_clip=1.0)
    noisy = run(dp_clip=1.0, dp_sigma=0.5)
    assert not torch.equal(
        quiet.final_state["net.0.weight"], noisy.final_state["net.0.weight"]
    )
    # buffers are never noised: running_var must stay finite and >= 0
    var = noisy.final_state["net.1.running_var"]
    assert torch.isfinite(var).all() and (var >= 0).all()
    for entry in noisy.round_metrics:
        assert np.isfinite(entry["test"]["eer"])


def test_dp_extreme_noise_records_nan_instead_of_crashing():
    """Regression (2026-07-12 day-6 job): sigma large enough to diverge the
    model produced NaN scores -> sklearn ValueError -> the whole GPU chain
    died and queued runs never started. Divergence must be RECORDED, not
    raised."""
    from conftest import TinyBNCNN

    clients, test_loader = _setup(n=64)
    cfg = _fed_cfg(rounds=2, dp_clip=1.0, dp_sigma=1e6)
    result = run_federated(
        model_fn=TinyBNCNN, client_datasets=clients, val_loader=None,
        test_loaders={"test": test_loader}, cfg=cfg,
    )
    assert len(result.round_metrics) == 2  # completed despite divergence
    last = result.round_metrics[-1]["test"]
    assert np.isnan(last["eer"]) or last["eer"] >= 0.0  # NaN row is legal


def test_dp_sigma_requires_clip():
    clients, test_loader = _setup(n=32)
    cfg = _fed_cfg(dp_sigma=0.01)
    import pytest

    with pytest.raises(ValueError, match="dp_sigma"):
        run_federated(
            model_fn=TinyCNN, client_datasets=clients, val_loader=None,
            test_loaders={"test": test_loader}, cfg=cfg,
        )


def test_fedprox_and_fedavgm_with_batchnorm_buffers():
    """Regression (2026-07-12 P1.1 failures): with BN in the model,
    (a) FedProx crashed — positional zip paired parameters with BN buffers;
    (b) FedAvgM produced NaN scores — momentum extrapolated running_var
    below zero. Buffers must take the plain weighted average; strategy math
    applies to named parameters only."""
    from conftest import TinyBNCNN

    clients, test_loader = _setup(n=64)
    for strategy in ("fedprox", "fedavgm"):
        cfg = _fed_cfg(strategy=strategy, rounds=4)
        result = run_federated(
            model_fn=TinyBNCNN, client_datasets=clients, val_loader=None,
            test_loaders={"test": test_loader}, cfg=cfg,
        )
        for entry in result.round_metrics:
            assert np.isfinite(entry["test"]["eer"]), strategy
        var = result.final_state["net.1.running_var"]
        assert torch.isfinite(var).all() and (var >= 0).all(), strategy
