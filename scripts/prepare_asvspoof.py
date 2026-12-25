"""Build the ASVspoof 2019 LA manifest (train/dev/eval) from the official
protocol files.

Usage:
    python scripts/prepare_asvspoof.py --root /path/to/LA --out data/manifests/asvspoof_la.csv

Expected layout under --root (official distribution):
    ASVspoof2019_LA_cm_protocols/ASVspoof2019.LA.cm.train.trn.txt
    ASVspoof2019_LA_cm_protocols/ASVspoof2019.LA.cm.dev.trl.txt
    ASVspoof2019_LA_cm_protocols/ASVspoof2019.LA.cm.eval.trl.txt
    ASVspoof2019_LA_train/flac/*.flac   (same for _dev, _eval)

Protocol line format: SPEAKER_ID UTT_ID - SYSTEM_ID KEY
where SYSTEM_ID is A01..A19 or '-', KEY is 'bonafide' or 'spoof'.
No audio conversion is performed: soundfile reads FLAC natively.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

PROTOCOLS = {
    "train": ("ASVspoof2019_LA_cm_protocols/ASVspoof2019.LA.cm.train.trn.txt",
              "ASVspoof2019_LA_train/flac"),
    "dev": ("ASVspoof2019_LA_cm_protocols/ASVspoof2019.LA.cm.dev.trl.txt",
            "ASVspoof2019_LA_dev/flac"),
    "eval": ("ASVspoof2019_LA_cm_protocols/ASVspoof2019.LA.cm.eval.trl.txt",
             "ASVspoof2019_LA_eval/flac"),
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="path to the LA/ directory")
    ap.add_argument("--out", default="data/manifests/asvspoof_la.csv")
    args = ap.parse_args()

    root = Path(args.root)
    rows = []
    for split, (proto_rel, audio_rel) in PROTOCOLS.items():
        proto = root / proto_rel
        if not proto.exists():
            raise FileNotFoundError(proto)
        n_missing = 0
        for line in proto.read_text().strip().splitlines():
            parts = line.split()
            speaker, utt, _, system, key = parts[:5]
            if key not in {"bonafide", "spoof"}:
                raise ValueError(f"Unexpected key {key!r} in {proto}; expected 'bonafide' or 'spoof'")
            wav = root / audio_rel / f"{utt}.flac"
            if not wav.exists():
                n_missing += 1
                continue
            rows.append(
                dict(
                    path=str(wav),
                    label=0 if key == "bonafide" else 1,
                    speaker=speaker,
                    attack=system,
                    split=split,
                )
            )
        print(f"{split}: parsed, {n_missing} missing audio files skipped")

    df = pd.DataFrame(rows)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(df.groupby(["split", "label"]).size())
    print(f"wrote {out} ({len(df)} rows)")


if __name__ == "__main__":
    main()
