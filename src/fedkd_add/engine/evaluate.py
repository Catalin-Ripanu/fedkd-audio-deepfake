"""Evaluation loop: produces raw P(spoof) scores plus the metric suite.

Raw scores are always returned (and saved by the scripts) so that
post-hoc analyses - bootstrap CIs, per-attack EER, score fusion, DET
curves - never require re-running inference.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from ..metrics import compute_metrics


@torch.no_grad()
def collect_scores(
    model: torch.nn.Module, loader: DataLoader, device: str = "cpu"
) -> tuple[np.ndarray, np.ndarray]:
    """Run inference; returns (scores P(spoof), labels)."""
    model.eval()
    model.to(device)
    scores, labels = [], []
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        logits = model(x)
        p_spoof = F.softmax(logits, dim=-1)[:, 1]
        scores.append(p_spoof.cpu().numpy())
        labels.append(np.asarray(y))
    return np.concatenate(scores), np.concatenate(labels)


def evaluate_model(
    model: torch.nn.Module, loader: DataLoader, device: str = "cpu"
) -> dict:
    scores, labels = collect_scores(model, loader, device)
    metrics = compute_metrics(scores, labels)
    metrics["scores"] = scores.tolist()
    metrics["labels"] = labels.tolist()
    return metrics
