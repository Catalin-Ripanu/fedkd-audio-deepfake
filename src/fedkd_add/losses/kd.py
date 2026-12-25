"""Knowledge-distillation losses.

Implements the dissertation's baseline losses plus the paper's methodological
contribution (adaptive multi-teacher weighting):

- ``KDLoss``: Hinton et al. (2015),
  L = alpha * T^2 * KL(softmax(zs/T) || softmax(zt/T)) + (1-alpha) * CE.
- ``MultiTeacherKDLoss``: aggregates K teacher logit sets into one soft
  target. Aggregation modes:
    * ``uniform``  - plain average (dissertation baseline);
    * ``fixed``    - static per-teacher weights (e.g. from validation EER);
    * ``entropy``  - per-sample confidence weighting: teachers that are
      confident on a given sample get more weight,
      w_k(x) = softmax(-H_k(x) / tau_w). This directly addresses the
      dissertation's observed failure mode where a weak teacher in the
      ensemble caps the student ("noise in the distillation signal").
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def teacher_weights_from_val_eers(val_eers: list[float], tau: float = 0.05) -> list[float]:
    """Fixed multi-teacher weights from validation EERs (TASKS T4).

    w_t = softmax(-EER_t / tau): lower dev EER -> larger weight; tau=0.05
    means a 5-pp EER gap changes the odds by ~e. Feed the result to
    ``MultiTeacherKDLoss(aggregation="fixed", teacher_weights=...)`` via the
    ``kd.teacher_weights`` config key.
    """
    if tau <= 0:
        raise ValueError("tau must be positive")
    t = torch.tensor(val_eers, dtype=torch.float64)
    return F.softmax(-t / tau, dim=0).tolist()


class KDLoss(nn.Module):
    def __init__(self, temperature: float = 4.0, alpha: float = 0.5) -> None:
        super().__init__()
        if not 0.0 <= alpha <= 1.0:
            raise ValueError("alpha must be in [0, 1]")
        self.T = temperature
        self.alpha = alpha
        self.ce = nn.CrossEntropyLoss()

    def kd_term(self, student_logits: torch.Tensor, teacher_probs_T: torch.Tensor) -> torch.Tensor:
        """KL(teacher || student) at temperature T, scaled by T^2.

        ``teacher_probs_T`` are teacher probabilities already softened at T.
        """
        log_p_student = F.log_softmax(student_logits / self.T, dim=-1)
        kl = F.kl_div(log_p_student, teacher_probs_T, reduction="batchmean")
        return kl * (self.T**2)

    def forward(
        self,
        student_logits: torch.Tensor,
        teacher_logits: torch.Tensor,
        targets: torch.Tensor,
    ) -> torch.Tensor:
        teacher_probs_T = F.softmax(teacher_logits.detach() / self.T, dim=-1)
        loss_kd = self.kd_term(student_logits, teacher_probs_T)
        loss_ce = self.ce(student_logits, targets)
        return self.alpha * loss_kd + (1.0 - self.alpha) * loss_ce


class MultiTeacherKDLoss(KDLoss):
    AGGREGATIONS = ("uniform", "fixed", "entropy")

    def __init__(
        self,
        temperature: float = 4.0,
        alpha: float = 0.5,
        aggregation: str = "uniform",
        teacher_weights: list[float] | None = None,
        weight_temperature: float = 1.0,
    ) -> None:
        super().__init__(temperature=temperature, alpha=alpha)
        if aggregation not in self.AGGREGATIONS:
            raise ValueError(f"aggregation must be one of {self.AGGREGATIONS}")
        self.aggregation = aggregation
        self.weight_temperature = weight_temperature
        if aggregation == "fixed":
            if teacher_weights is None:
                raise ValueError("fixed aggregation requires teacher_weights")
            w = torch.tensor(teacher_weights, dtype=torch.float32)
            self.register_buffer("fixed_w", w / w.sum())

    def aggregate(self, teacher_logits_list: list[torch.Tensor]) -> torch.Tensor:
        """Return aggregated teacher probabilities at temperature T: [B, C]."""
        probs = torch.stack(
            [F.softmax(t.detach() / self.T, dim=-1) for t in teacher_logits_list]
        )  # [K, B, C]
        if self.aggregation == "uniform":
            return probs.mean(dim=0)
        if self.aggregation == "fixed":
            w = self.fixed_w.to(probs.device).view(-1, 1, 1)  # [K,1,1]
            return (probs * w).sum(dim=0)
        # entropy: per-sample weights, teachers with lower predictive entropy
        # (higher confidence) receive higher weight.
        entropy = -(probs.clamp_min(1e-12).log() * probs).sum(dim=-1)  # [K, B]
        w = F.softmax(-entropy / self.weight_temperature, dim=0)  # [K, B]
        return (probs * w.unsqueeze(-1)).sum(dim=0)

    def forward(
        self,
        student_logits: torch.Tensor,
        teacher_logits_list: list[torch.Tensor],
        targets: torch.Tensor,
    ) -> torch.Tensor:
        teacher_probs_T = self.aggregate(teacher_logits_list)
        loss_kd = self.kd_term(student_logits, teacher_probs_T)
        loss_ce = self.ce(student_logits, targets)
        return self.alpha * loss_kd + (1.0 - self.alpha) * loss_ce
