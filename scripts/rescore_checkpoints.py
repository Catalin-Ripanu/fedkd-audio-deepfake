"""Re-score saved checkpoints -> per-run tagged score files (TASKS T0.1/T14).

Day-1/2/3 context: until 2026-07-11 all runs in an exp dir overwrote one
scores_<split>.npz, and federated runs never saved scores at all. This script
walks results/<exp>/<tag>.pt + <tag>.json pairs, rebuilds the model from the
run's own saved config, evaluates in-domain (LA eval) + out-of-domain (ITW),
writes <tag>_scores_<split>.npz, and cross-checks the recomputed EER against
the stored JSON (warns above 0.1 pp). Idempotent: existing score files are
skipped, so it can resume after a walltime kill.

    python scripts/rescore_checkpoints.py results/centralized_mfcc results/fl_r50
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf

import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import REPO_ROOT, build_model_from_cfg, standard_loaders  # noqa: E402

from fedkd_add.engine import collect_scores  # noqa: E402
from fedkd_add.metrics import compute_eer  # noqa: E402


def rescore_run(json_path: Path, device: str) -> None:
    tag = json_path.stem
    ckpt = json_path.with_suffix(".pt")
    if not ckpt.exists():
        print(f"skip {tag}: no checkpoint")
        return
    outs = {s: json_path.parent / f"{tag}_scores_{s}.npz" for s in ("in_domain", "out_domain")}
    if all(p.exists() for p in outs.values()):
        print(f"skip {tag}: score files exist")
        return

    data = json.load(open(json_path))
    cfg = OmegaConf.create(data["config"])
    cfg.device = device
    _, loaders = standard_loaders(cfg)
    model = build_model_from_cfg(cfg)
    model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))

    stored = data.get("metrics") or data.get("final") or {}
    for split, out in outs.items():
        scores, labels = collect_scores(model, loaders[split], device)
        np.savez_compressed(out, scores=scores, labels=labels)
        eer = compute_eer(scores, labels)[0]
        ref = stored.get(split, {}).get("eer")
        note = ""
        if ref is not None and abs(eer - ref) > 1e-3:
            note = f"  WARNING: JSON says {ref:.4f}"
        print(f"{tag} {split}: EER {eer:.4f}{note} -> {out.name}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+", help="results/<exp> dirs to rescore")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    for d in args.dirs:
        for json_path in sorted((REPO_ROOT / d).glob("*.json")):
            rescore_run(json_path, args.device)


if __name__ == "__main__":
    main()
