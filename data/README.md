# Data

Datasets are NOT committed. Expected local layout after download:

## ASVspoof 2019 LA (in-domain: train/dev/eval)

Download: https://datashare.ed.ac.uk/handle/10283/3336 (free registration).
Needed subset: `LA.zip` → unzip to e.g. `/data/asvspoof2019/LA/` containing
`ASVspoof2019_LA_train/`, `_dev/`, `_eval/`, and
`ASVspoof2019_LA_cm_protocols/`.

```bash
<path_to_your_python_bin_from_your_conda_env> scripts/prepare_asvspoof.py \
    --root /data/asvspoof2019/LA --out data/manifests/asvspoof_la.csv
```

Expected: 25,380 train / 24,844 dev / 71,237 eval rows; labels 0=bonafide,
1=spoof; attacks A01–A06 (train/dev), A07–A19 (eval).

## In-the-Wild (out-of-domain: eval ONLY)

Download: https://deepfake-total.com/in_the_wild (Müller et al., 2022).
Unzip to e.g. `/data/in_the_wild/release_in_the_wild/` (contains `meta.csv`
and the wav files).

```bash
<path_to_your_python_bin_from_your_conda_env> scripts/prepare_itw.py \
    --root /data/in_the_wild/release_in_the_wild \
    --out data/manifests/in_the_wild.csv
```

Expected: 31,779 rows (19,963 bona-fide / 11,816 spoof), all split='eval'.
**Never train on ITW** — it is strictly the out-of-domain test set.

## Feature cache

```bash
for K in mfcc lfcc logmel; do
  <path_to_your_python_bin_from_your_conda_env> scripts/precompute_features.py \
      data.features_dir=features_cache/$K data.feature.kind=$K \
      manifest=data/manifests/asvspoof_la.csv
  <path_to_your_python_bin_from_your_conda_env> scripts/precompute_features.py \
      data.features_dir=features_cache/$K data.feature.kind=$K \
      manifest=data/manifests/in_the_wild.csv
done
```

Then set `data.features_dir=features_cache/mfcc` on every training command
(or add it to an overlay config).
