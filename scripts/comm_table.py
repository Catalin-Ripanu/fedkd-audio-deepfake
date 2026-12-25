"""Communication-cost table. Pure analysis.

Per federated experiment: shared model-state element count (inferred from
communication_mb_per_round = 2 * n_clients * n_state_elements * 4 / 1e6), MB
per round, rounds, and total MB. The state count includes buffers and can
exceed the trainable parameter count. FedKD phase-1 teachers train locally
and are never transmitted, so they add no parameter traffic.

    python scripts/comm_table.py results/fl_r50 results/fl_r18 results/flkd_r18
"""

from __future__ import annotations

import json
import re
import sys
from collections import defaultdict
from pathlib import Path


def main() -> None:
    paths = sys.argv[1:] or ["results/fl_r50", "results/fl_r18", "results/flkd_r18"]
    rows: dict = defaultdict(list)
    for p in paths:
        for f in sorted(Path(p).glob("*.json")):
            data = json.load(open(f))
            if "communication_mb_per_round" not in data:
                continue
            tag = re.sub(r"_seed\d+$", "", f.stem)
            n_clients = data["config"]["fed"]["n_clients"]
            mb = data["communication_mb_per_round"]
            rounds = len(data["round_metrics"])
            n_state_elements = mb * 1e6 / (2 * n_clients * 4)
            rows[(Path(p).name, tag)].append((n_state_elements, mb, rounds, mb * rounds))

    if not rows:
        raise SystemExit("no federated JSONs found")

    print(f"{'experiment':22s} {'model':28s} {'state(M)':>9s} {'MB/round':>9s} "
          f"{'rounds':>6s} {'total MB':>9s}")
    latex = []
    for (exp, tag), vals in sorted(rows.items()):
        n_state_elements, mb, rounds, total = vals[0]  # identical across seeds
        print(f"{exp:22s} {tag:28s} {n_state_elements/1e6:9.1f} {mb:9.1f} {rounds:6d} {total:9.0f}")
        latex.append(
            f"{tag.replace('_', ' ')} & {n_state_elements/1e6:.1f} & {mb:.1f} & {rounds} & {total:.0f} \\\\"
        )
    print("\n% ---- LaTeX rows (state elements M / MB per round / rounds / total MB) ----")
    for line in latex:
        print(line)


if __name__ == "__main__":
    main()
