"""Aggregate multi-seed results into mean +/- std tables (markdown + LaTeX).

    python scripts/aggregate_results.py results/centralized_mfcc results/fl_attack

Groups JSON files by (experiment dir, model tag without seed suffix) and
reports EER / AUROC / balanced accuracy for in-domain and out-of-domain.
LaTeX rows can be used in the associated paper.
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np


def collect(paths: list[str], select_round: str = "final") -> dict:
    groups: dict = defaultdict(list)
    for p in paths:
        for f in sorted(Path(p).glob("*.json")):
            with open(f) as fh:
                data = json.load(fh)
            tag = re.sub(r"_seed\d+$", "", f.stem)
            if "metrics" in data:  # centralized / kd runs
                m = data["metrics"]
            elif data.get("round_metrics"):  # federated runs
                rms = data["round_metrics"]
                if select_round == "dev":
                    # dev-selected round = the same model-selection rule the
                    # centralized runs use (early stop on dev EER); guards
                    # against last-round blow-ups (fl_avgm seed44, 2026-07-12)
                    entry = min(
                        rms, key=lambda r: r.get("dev", {}).get("eer", float("inf"))
                    )
                else:
                    entry = rms[-1]
                m = {k: v for k, v in entry.items() if k not in ("round", "dev")}
            else:
                continue
            groups[(Path(p).name, tag)].append(m)
    return groups


def fmt(vals: list[float]) -> str:
    arr = np.array(vals, dtype=float) * 100
    if len(arr) == 1:
        return f"{arr[0]:.2f}"
    return f"{arr.mean():.2f}±{arr.std(ddof=1):.2f}"


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="*", default=["results"])
    ap.add_argument(
        "--select-round", choices=("final", "dev"), default="final",
        help="federated runs: report the last round (default) or the round "
             "with the best dev EER (matches the centralized early-stop rule)",
    )
    args = ap.parse_args()
    groups = collect(args.paths, select_round=args.select_round)
    if not groups:
        print("no result JSONs found")
        return

    if args.select_round == "dev":
        print("(federated rows: dev-EER-selected round, not final round)")
    print(f"{'experiment':30s} {'model':28s} {'n':>2s}  "
          f"{'ID EER':>12s} {'ID AUROC':>12s}  {'OOD EER':>12s} {'OOD AUROC':>12s}")
    latex = []
    for (exp, tag), runs in sorted(groups.items()):
        def col(split, key):
            vals = [r[split][key] for r in runs if split in r and key in r[split]]
            return fmt(vals) if vals else "-"

        row = (exp, tag, len(runs),
               col("in_domain", "eer"), col("in_domain", "auroc"),
               col("out_domain", "eer"), col("out_domain", "auroc"))
        print(f"{row[0]:30s} {row[1]:28s} {row[2]:2d}  "
              f"{row[3]:>12s} {row[4]:>12s}  {row[5]:>12s} {row[6]:>12s}")
        latex.append(
            f"{tag.replace('_', ' ')} & {row[3]} & {row[4]} & {row[5]} & {row[6]} \\\\"
        )

    print("\n% ---- LaTeX rows (EER / AUROC, in-domain then OOD) ----")
    for line in latex:
        print(line)


if __name__ == "__main__":
    main()
