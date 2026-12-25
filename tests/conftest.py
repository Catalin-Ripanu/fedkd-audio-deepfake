"""Shared fixtures: synthetic audio + manifests + tiny models.

All tests run on CPU in seconds and require no datasets or downloads
(pretrained=False everywhere).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import soundfile as sf
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fedkd_add.data import FeatureExtractor  # noqa: E402

SR = 16000


class TinyCNN(nn.Module):
    """Small model for fast train/federated smoke tests. Accepts [B,1,F,T]."""

    def __init__(self, num_classes: int = 2, width: int = 8) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, width, 3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(4),
            nn.Flatten(),
            nn.Linear(width * 16, num_classes),
        )

    def forward(self, x):
        return self.net(x)


class TinyBNCNN(nn.Module):
    """TinyCNN + BatchNorm: state_dict interleaves buffers (running_mean/var/
    num_batches_tracked) with parameters, like the real ResNets. Regression
    model for the 2026-07-12 FedProx/FedAvgM buffer-misalignment bugs."""

    def __init__(self, num_classes: int = 2, width: int = 8) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, width, 3, padding=1),
            nn.BatchNorm2d(width),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(4),
            nn.Flatten(),
            nn.Linear(width * 16, num_classes),
        )

    def forward(self, x):
        return self.net(x)


def make_synthetic_features(
    n: int, f: int = 16, t: int = 24, separation: float = 2.0, seed: int = 0
):
    """Two-class Gaussian 'feature images': trivially separable when
    separation >> 0. Returns (X [n,1,f,t], y [n])."""
    g = torch.Generator().manual_seed(seed)
    y = torch.arange(n) % 2
    X = torch.randn(n, 1, f, t, generator=g)
    X[y == 1] += separation
    return X, y


@pytest.fixture(scope="session")
def audio_dir(tmp_path_factory) -> Path:
    """8 small wavs: even index = sine (label 0), odd = noise (label 1)."""
    d = tmp_path_factory.mktemp("audio")
    rng = np.random.default_rng(0)
    tt = np.linspace(0, 0.5, int(SR * 0.5), endpoint=False)
    for i in range(8):
        if i % 2 == 0:
            wav = 0.5 * np.sin(2 * np.pi * (200 + 50 * i) * tt)
        else:
            wav = 0.3 * rng.standard_normal(len(tt))
        sf.write(d / f"utt{i}.wav", wav.astype(np.float32), SR)
    return d


@pytest.fixture(scope="session")
def manifest_df(audio_dir) -> pd.DataFrame:
    rows = []
    speakers = ["s1", "s1", "s2", "s2", "s3", "s3", "s4", "s4"]
    attacks = ["-", "A01", "-", "A02", "-", "A01", "-", "A03"]
    for i in range(8):
        rows.append(
            dict(
                path=str(audio_dir / f"utt{i}.wav"),
                label=i % 2,
                speaker=speakers[i],
                attack=attacks[i],
                split="train" if i < 6 else "eval",
            )
        )
    return pd.DataFrame(rows)


@pytest.fixture(scope="session")
def manifest_csv(manifest_df, tmp_path_factory) -> Path:
    p = tmp_path_factory.mktemp("manifests") / "toy.csv"
    manifest_df.to_csv(p, index=False)
    return p


@pytest.fixture()
def small_fe() -> FeatureExtractor:
    return FeatureExtractor(
        kind="mfcc", sample_rate=SR, n_coeffs=13, n_fft=512,
        hop_length=256, duration=0.5,
    )
