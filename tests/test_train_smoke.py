"""End-to-end smoke tests on synthetic separable data (CPU, seconds)."""

import torch
from torch.utils.data import DataLoader, TensorDataset

from conftest import TinyCNN, make_synthetic_features
from fedkd_add.engine import TrainConfig, collect_scores, train_model
from fedkd_add.losses import KDLoss, MultiTeacherKDLoss
from fedkd_add.metrics import compute_eer


def _loaders(n=96, separation=3.0, seed=0):
    X, y = make_synthetic_features(n, separation=separation, seed=seed)
    tr = TensorDataset(X[: n // 2], y[: n // 2])
    va = TensorDataset(X[n // 2 :], y[n // 2 :])
    return (
        DataLoader(tr, batch_size=16, shuffle=True),
        DataLoader(va, batch_size=32),
    )


def test_training_learns_separable_data():
    torch.manual_seed(0)
    train_loader, val_loader = _loaders()
    model = TinyCNN()
    cfg = TrainConfig(epochs=5, lr=1e-2, patience=0, device="cpu")
    result = train_model(model, train_loader, val_loader, cfg)
    assert result.best_val_eer < 0.15
    assert result.history[-1]["train_loss"] < result.history[0]["train_loss"]


def test_early_stopping_restores_best_state():
    torch.manual_seed(0)
    train_loader, val_loader = _loaders()
    model = TinyCNN()
    cfg = TrainConfig(epochs=50, lr=1e-2, patience=2, device="cpu")
    result = train_model(model, train_loader, val_loader, cfg)
    assert len(result.history) < 50  # stopped early
    scores, labels = collect_scores(model, val_loader, "cpu")
    eer, _ = compute_eer(scores, labels)
    assert abs(eer - result.best_val_eer) < 0.05  # best weights restored


def test_kd_training_runs_and_learns():
    torch.manual_seed(0)
    train_loader, val_loader = _loaders()
    teacher = TinyCNN(width=16)
    tcfg = TrainConfig(epochs=4, lr=1e-2, patience=0, device="cpu")
    train_model(teacher, train_loader, val_loader, tcfg)

    student = TinyCNN(width=4)
    kd = KDLoss(temperature=4.0, alpha=0.7)
    result = train_model(
        student, train_loader, val_loader, tcfg, teachers=[teacher], kd_loss=kd
    )
    assert result.best_val_eer < 0.25


def test_multi_teacher_kd_training_runs():
    torch.manual_seed(0)
    train_loader, val_loader = _loaders(n=64)
    teachers = [TinyCNN(width=8), TinyCNN(width=16)]
    tcfg = TrainConfig(epochs=2, lr=1e-2, patience=0, device="cpu")
    for t in teachers:
        train_model(t, train_loader, None, tcfg)
    student = TinyCNN(width=4)
    kd = MultiTeacherKDLoss(aggregation="entropy", alpha=0.5)
    result = train_model(
        student, train_loader, val_loader, tcfg, teachers=teachers, kd_loss=kd
    )
    assert all(torch.isfinite(torch.tensor(h["train_loss"])) for h in result.history)


def test_fedprox_term_changes_loss():
    torch.manual_seed(0)
    train_loader, val_loader = _loaders(n=64)
    model = TinyCNN()
    # dict keyed by parameter name (2026-07-12: positional lists misalign on
    # models with buffers, see _proximal_term)
    global_params = {
        name: p.detach().clone() + 1.0 for name, p in model.named_parameters()
    }
    cfg = TrainConfig(epochs=1, lr=1e-3, patience=0, device="cpu", fedprox_mu=10.0)
    result = train_model(
        model, train_loader, val_loader, cfg,
        global_params=global_params,
    )
    cfg0 = TrainConfig(epochs=1, lr=1e-3, patience=0, device="cpu")
    torch.manual_seed(0)
    model0 = TinyCNN()
    result0 = train_model(model0, train_loader, val_loader, cfg0)
    assert result.history[0]["train_loss"] > result0.history[0]["train_loss"]
