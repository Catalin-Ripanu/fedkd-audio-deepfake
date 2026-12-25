"""Precompute feature tensors for a manifest (massively speeds up epochs;
the ASVspoof eval set alone is ~71k FLAC files).

Usage:
    python scripts/precompute_features.py -c configs/default.yaml \
        data.features_dir=features_cache/mfcc \
        [manifest=data/manifests/asvspoof_la.csv]

Writes <features_dir>/<n>.pt (one tensor [1, F, T] per row) and index.csv
mapping audio path -> feature file. Run once per front-end (mfcc/lfcc/logmel)
and per manifest; files accumulate in the same index.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import REPO_ROOT, build_feature_extractor, load_config  # noqa: E402

from fedkd_add.data import load_audio, read_manifest  # noqa: E402


class _ExtractDataset(Dataset):
    def __init__(self, df: pd.DataFrame, fe) -> None:
        self.df = df
        self.fe = fe

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        row = self.df.iloc[i]
        wav = load_audio(row["path"], target_sr=self.fe.sample_rate)
        feats = self.fe(wav.unsqueeze(0)).squeeze(0)
        return i, feats


def main() -> None:
    cfg = load_config()
    manifest_path = cfg.get("manifest", cfg.data.asvspoof_manifest)
    if not cfg.data.features_dir:
        raise SystemExit("set data.features_dir=features_cache/<kind>")

    fdir = REPO_ROOT / cfg.data.features_dir
    fdir.mkdir(parents=True, exist_ok=True)
    index_file = fdir / "index.csv"
    index = (
        pd.read_csv(index_file)
        if index_file.exists()
        else pd.DataFrame(columns=["path", "feature_file"])
    )
    done = set(index["path"])

    df = read_manifest(str(REPO_ROOT / manifest_path))
    todo = df[~df["path"].isin(done)].reset_index(drop=True)
    print(f"{len(df)} rows in manifest, {len(todo)} to extract")
    if len(todo) == 0:
        return

    fe = build_feature_extractor(cfg)
    ds = _ExtractDataset(todo, fe)
    loader = DataLoader(
        ds, batch_size=None, num_workers=int(cfg.data.num_workers), shuffle=False
    )

    start = len(index)
    new_rows = []
    for i, feats in tqdm(loader, total=len(ds)):
        fname = f"{start + int(i)}.pt"
        torch.save(feats.clone(), fdir / fname)
        new_rows.append({"path": todo.iloc[int(i)]["path"], "feature_file": fname})
        if len(new_rows) % 5000 == 0:
            pd.concat([index, pd.DataFrame(new_rows)]).to_csv(index_file, index=False)

    pd.concat([index, pd.DataFrame(new_rows)]).to_csv(index_file, index=False)
    print(f"wrote {len(new_rows)} feature files to {fdir}")


if __name__ == "__main__":
    main()
