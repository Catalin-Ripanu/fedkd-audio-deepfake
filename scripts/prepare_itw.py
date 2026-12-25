"""Build the In-the-Wild manifest.

The ENTIRE dataset is marked split='eval': ITW is used strictly as an
out-of-domain test set (standard cross-dataset protocol, Muller et al. 2022).
The dissertation's custom 70/15/15 ITW split is dropped on purpose - it was
never used for training and it makes numbers incomparable to prior work.

Usage:
    python scripts/prepare_itw.py --root /path/to/release_in_the_wild \
        --out data/manifests/in_the_wild.csv

Expected: <root>/meta.csv with columns file,speaker,label
(label in {bona-fide,spoof}); audio files under <root>/.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", default="data/manifests/in_the_wild.csv")
    args = ap.parse_args()

    root = Path(args.root)
    meta = pd.read_csv(root / "meta.csv")
    required = {"file", "speaker", "label"}
    if not required.issubset(meta.columns):
        raise ValueError(f"meta.csv must contain {required}, got {list(meta.columns)}")

    rows = []
    n_missing = 0
    for _, r in meta.iterrows():
        source_label = str(r["label"]).strip().lower()
        if source_label not in {"bona-fide", "spoof"}:
            raise ValueError(f"Unexpected label {source_label!r} in meta.csv; expected 'bona-fide' or 'spoof'")
        wav = root / str(r["file"])
        if not wav.exists():
            n_missing += 1
            continue
        rows.append(
            dict(
                path=str(wav),
                label=0 if source_label == "bona-fide" else 1,
                speaker=str(r["speaker"]),
                attack="-",
                split="eval",
            )
        )
    df = pd.DataFrame(rows)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"{n_missing} missing files skipped")
    print(df.groupby("label").size())
    print(f"wrote {out} ({len(df)} rows)")


if __name__ == "__main__":
    main()
