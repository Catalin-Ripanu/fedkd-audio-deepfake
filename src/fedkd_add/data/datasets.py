"""Manifest-driven datasets.

All experiments are driven by CSV manifests with columns:

    path,label,speaker,attack,split

- ``label``: 0 = bona-fide, 1 = spoof  (spoof is the positive class; all
  scores in this codebase are P(spoof), and EER follows that convention).
- ``attack``: ASVspoof system id (A01..A19) or '-' for bona-fide / unknown.
- ``split``: train / dev / eval  (ASVspoof official partitions). For
  In-the-Wild the manifest has a single split 'eval': the entire dataset is
  used as an out-of-domain test set (standard cross-dataset protocol; the
  dissertation's custom 70/15/15 ITW split is intentionally dropped).

Two dataset classes are provided: on-the-fly feature extraction from audio
files, and a precomputed-tensor variant for fast repeated epochs.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import pandas as pd
import torch
from torch.utils.data import Dataset

from .features import FeatureExtractor, load_audio

MANIFEST_COLUMNS = ["path", "label", "speaker", "attack", "split"]


def read_manifest(path: str, split: str | None = None) -> pd.DataFrame:
    df = pd.read_csv(path)
    missing = [c for c in MANIFEST_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"manifest {path} missing columns {missing}")
    if split is not None:
        df = df[df["split"] == split].reset_index(drop=True)
    if len(df) == 0:
        raise ValueError(f"manifest {path} has no rows (split={split!r})")
    return df


@dataclass
class Sample:
    features: torch.Tensor  # [1, F, T]
    label: int
    speaker: str
    attack: str


class AudioSpoofDataset(Dataset):
    """Loads audio from disk and extracts features on the fly."""

    def __init__(
        self,
        manifest: pd.DataFrame,
        feature_extractor: FeatureExtractor,
        audio_root: str = "",
    ) -> None:
        self.df = manifest.reset_index(drop=True)
        self.fe = feature_extractor
        self.audio_root = audio_root

    def __len__(self) -> int:
        return len(self.df)

    @property
    def labels(self) -> torch.Tensor:
        return torch.tensor(self.df["label"].values, dtype=torch.long)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        path = os.path.join(self.audio_root, row["path"])
        wav = load_audio(path, target_sr=self.fe.sample_rate)
        with torch.no_grad():
            feats = self.fe(wav.unsqueeze(0)).squeeze(0)  # [1, F, T]
        return feats, int(row["label"])


class PrecomputedFeatureDataset(Dataset):
    """Loads features precomputed by ``scripts/precompute_features.py``.

    Expects a directory with one ``.pt`` file per manifest row (named by row
    index) or a single stacked tensor file. Using per-row files keeps memory
    bounded for the 71k-utterance ASVspoof eval set.
    """

    def __init__(self, manifest: pd.DataFrame, feature_dir: str) -> None:
        self.df = manifest.reset_index(drop=True)
        self.feature_dir = feature_dir
        index_file = os.path.join(feature_dir, "index.csv")
        if not os.path.exists(index_file):
            raise FileNotFoundError(
                f"{index_file} not found - run scripts/precompute_features.py first"
            )
        self.index = pd.read_csv(index_file)
        merged = self.df.merge(self.index, on="path", how="left", suffixes=("", "_idx"))
        if merged["feature_file"].isna().any():
            n = int(merged["feature_file"].isna().sum())
            raise ValueError(f"{n} manifest rows have no precomputed features")
        self.feature_files = merged["feature_file"].tolist()

    def __len__(self) -> int:
        return len(self.df)

    @property
    def labels(self) -> torch.Tensor:
        return torch.tensor(self.df["label"].values, dtype=torch.long)

    def __getitem__(self, idx: int):
        feats = torch.load(
            os.path.join(self.feature_dir, self.feature_files[idx]),
            map_location="cpu",
            weights_only=True,
        )
        return feats, int(self.df.iloc[idx]["label"])
