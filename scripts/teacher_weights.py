"""Print fixed multi-teacher KD weights from centralized dev EERs (TASKS T4).

Reads results/<exp>/<model>_seed<seed>.json (best_val_eer) for each teacher and
prints w_t = softmax(-EER_t / tau) as a dotlist-ready value, e.g.:

    $ python scripts/teacher_weights.py --seed 42
    [0.53114,0.30217,0.16669]

Used by jobs/day3_multiteacher.sh to build the kd.teacher_weights override so
the weights (and their provenance) end up recorded in each run's result JSON.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from fedkd_add.losses import teacher_weights_from_val_eers  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--exp", default="centralized_mfcc", help="teacher exp_name")
    p.add_argument("--models", nargs="+", default=["resnet18", "resnet50", "vit_b_16"])
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--tau", type=float, default=0.05)
    args = p.parse_args()

    eers = []
    for m in args.models:
        path = REPO_ROOT / "results" / args.exp / f"{m}_seed{args.seed}.json"
        with open(path) as f:
            eers.append(float(json.load(f)["best_val_eer"]))
    w = teacher_weights_from_val_eers(eers, tau=args.tau)
    print("[" + ",".join(f"{x:.5f}" for x in w) + "]")


if __name__ == "__main__":
    main()
