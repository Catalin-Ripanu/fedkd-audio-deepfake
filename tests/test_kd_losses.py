import pytest
import torch
import torch.nn.functional as F

from fedkd_add.losses import KDLoss, MultiTeacherKDLoss


def _batch(seed=0, b=16, c=2):
    g = torch.Generator().manual_seed(seed)
    student = torch.randn(b, c, generator=g, requires_grad=True)
    teacher = torch.randn(b, c, generator=g)
    targets = torch.randint(0, c, (b,), generator=g)
    return student, teacher, targets


def test_alpha_zero_is_pure_ce():
    s, t, y = _batch()
    kd = KDLoss(temperature=4.0, alpha=0.0)
    assert torch.allclose(kd(s, t, y), F.cross_entropy(s, y), atol=1e-6)


def test_kd_term_zero_when_student_equals_teacher():
    s, _, y = _batch()
    kd = KDLoss(temperature=2.0, alpha=1.0)
    loss = kd(s, s.detach().clone(), y)
    assert loss.abs() < 1e-6


def test_kd_loss_backward_and_alpha_validation():
    s, t, y = _batch()
    KDLoss(alpha=0.5)(s, t, y).backward()
    assert s.grad is not None
    with pytest.raises(ValueError):
        KDLoss(alpha=1.5)


def test_multi_teacher_uniform_equals_mean_of_probs():
    s, _, y = _batch()
    t1, t2 = torch.randn(16, 2), torch.randn(16, 2)
    mt = MultiTeacherKDLoss(temperature=3.0, alpha=1.0, aggregation="uniform")
    agg = mt.aggregate([t1, t2])
    expected = (F.softmax(t1 / 3.0, -1) + F.softmax(t2 / 3.0, -1)) / 2
    assert torch.allclose(agg, expected, atol=1e-6)


def test_multi_teacher_fixed_weights():
    t1, t2 = torch.randn(8, 2), torch.randn(8, 2)
    mt = MultiTeacherKDLoss(aggregation="fixed", teacher_weights=[3.0, 1.0])
    agg = mt.aggregate([t1, t2])
    p1 = F.softmax(t1 / mt.T, -1)
    p2 = F.softmax(t2 / mt.T, -1)
    assert torch.allclose(agg, 0.75 * p1 + 0.25 * p2, atol=1e-6)
    with pytest.raises(ValueError):
        MultiTeacherKDLoss(aggregation="fixed")


def test_entropy_aggregation_favors_confident_teacher():
    b = 8
    confident = torch.zeros(b, 2)
    confident[:, 1] = 10.0            # near one-hot on class 1
    uncertain = torch.zeros(b, 2)     # uniform
    mt = MultiTeacherKDLoss(temperature=1.0, aggregation="entropy",
                            weight_temperature=0.5)
    agg = mt.aggregate([confident, uncertain])
    # aggregated target must be much closer to the confident teacher
    assert (agg[:, 1] > 0.85).all()


def test_multi_teacher_full_loss_backward():
    s, _, y = _batch()
    teachers = [torch.randn(16, 2) for _ in range(3)]
    for mode in ("uniform", "entropy"):
        s2 = s.detach().clone().requires_grad_(True)
        mt = MultiTeacherKDLoss(aggregation=mode)
        loss = mt(s2, teachers, y)
        assert torch.isfinite(loss)
        loss.backward()
        assert s2.grad is not None


def test_teacher_weights_from_val_eers():
    from fedkd_add.losses import teacher_weights_from_val_eers

    # lower dev EER => higher weight; weights sum to 1 (TASKS T4 formula)
    w = teacher_weights_from_val_eers([0.02, 0.05, 0.13], tau=0.05)
    assert abs(sum(w) - 1.0) < 1e-9
    assert w[0] > w[1] > w[2]
    # equal EERs => uniform
    w_eq = teacher_weights_from_val_eers([0.1, 0.1, 0.1], tau=0.05)
    assert all(abs(x - 1 / 3) < 1e-9 for x in w_eq)
    # exact softmax value for a hand-computed 2-teacher case
    w2 = teacher_weights_from_val_eers([0.0, 0.05], tau=0.05)
    expected = 1.0 / (1.0 + torch.e ** -1)
    assert abs(w2[0] - expected) < 1e-6
    with pytest.raises(ValueError):
        teacher_weights_from_val_eers([0.1, 0.2], tau=0.0)
