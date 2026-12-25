# Reproducing the study

Run commands from the repository root in Bash. Set the Python executable for your environment:

```bash
export PY=python3
```

The release was validated with Python 3.12 and the package versions in `environment.yml`. GPU results can vary with hardware, CUDA, and library versions. Deterministic mode is not forced, and cuDNN benchmarking is enabled.

Create and activate that environment before installation, or set `PY` to the interpreter of an existing compatible environment. Use the same interpreter for installation, testing, aggregation, and training.

```bash
conda env create -f environment.yml
conda activate fedkd-add
export PY=python3
```

## 1. JSON-only table validation

No audio, checkpoints, or GPU are needed for this step. NumPy is sufficient for aggregation.

```bash
"$PY" -m pip install -e ".[dev]"
make -s tables PY="$PY" > results/analysis/tables_final_round.txt
make -s tables-dev PY="$PY" > results/analysis/tables_dev_round.txt
```

The Makefile's explicit allowlist contains 21 canonical experiment directories, covering 32 configurations and 96 three-seed runs. It excludes one-seed probes and the removed obsolete DP run.

`tables-dev` selects the minimum-development-EER round independently for each seed and federated JSON file. `tables` selects the final round. Centralized and KD JSON files already contain metrics from their development-selected checkpoints.

`aggregate_results.py` prints AUROC on a 0-to-100 scale. Divide it by 100 for the paper's 0-to-1 AUROC tables. The script provides rows and metrics, not every caption, parameter column, per-seed column, or prior-work entry.

## 2. Datasets and feature caches

Download ASVspoof 2019 LA and In-the-Wild only from their official sources, then set local paths:

```bash
export LA_ROOT=/path/to/ASVspoof2019_LA
export ITW_ROOT=/path/to/in_the_wild
```

Build manifests:

```bash
"$PY" scripts/prepare_asvspoof.py \
  --root "$LA_ROOT" --out data/manifests/asvspoof_la.csv
"$PY" scripts/prepare_itw.py \
  --root "$ITW_ROOT" --out data/manifests/in_the_wild.csv
```

Expected rows are 25,380 ASVspoof train, 24,844 development, and 71,237 evaluation, plus 31,779 In-the-Wild evaluation utterances. Labels are 0 for bona-fide and 1 for spoof. In-the-Wild is evaluation-only.

Build all six feature caches:

```bash
for K in mfcc lfcc logmel; do
  for M in asvspoof_la in_the_wild; do
    "$PY" scripts/precompute_features.py \
      data.features_dir="features_cache/$K" \
      data.feature.kind="$K" \
      manifest="data/manifests/$M.csv" \
      data.num_workers=16
  done
done
```

The same six commands are available as `make features PY="$PY" FEATURES_ROOT=features_cache LA_MANIFEST=data/manifests/asvspoof_la.csv ITW_MANIFEST=data/manifests/in_the_wild.csv NUM_WORKERS=16`.

The recorded feature caches are about 3.2 GB per front end. Audio, checkpoints, and additional score files need more storage. ImageNet weights must be downloadable or cached before the first model construction.

Keep all precompute commands that share a feature directory sequential. Numeric tensor filenames and shared index updates are not safe for concurrent writers. If you run extraction in parallel, use separate feature directories.

Feature caches are valid only for the exact extraction settings and source manifest used to build them. Do not reuse a cache after changing front end, duration, FFT, hop, standardization, or audio paths; rebuild it instead.

Manifests contain absolute audio paths. If you move extracted audio, rebuild the manifests and feature caches. Do not point a run at a cache built for another front end.

## 3. Centralized baselines

Before any training in Sections 3-9, work in a separate clone and move the entire `results/` directory to a backup outside that clone if you want to preserve the reference results. Recreate `results/` for new outputs. Training overwrites JSON files, and centralized/KD training also overwrites tagged NPZ files. Regenerate every seed of a configuration before aggregating it; partial retraining can mix old and new seed generations. After federated training, complete Section 12 before Section 11 so new federated checkpoints are rescored before any paired analysis. Otherwise, new centralized scores can be mixed with old federated scores.

These 18 runs cover all centralized paper configurations. Each experiment needs its own three seeds.

```bash
for M in resnet18 resnet50 vit_b_16; do
  for S in 42 43 44; do
    "$PY" scripts/train_centralized.py \
      model.name="$M" seed="$S" exp_name=centralized_mfcc \
      data.features_dir=features_cache/mfcc data.feature.kind=mfcc \
      data.num_workers=8
  done
done

for K in lfcc logmel; do
  for S in 42 43 44; do
    "$PY" scripts/train_centralized.py \
      model.name=resnet18 seed="$S" exp_name="centralized_$K" \
      data.features_dir="features_cache/$K" data.feature.kind="$K" \
      data.num_workers=8
  done
done

for S in 42 43 44; do
  "$PY" scripts/train_centralized.py \
    model.name=resnet50 seed="$S" exp_name=centralized_logmel \
    data.features_dir=features_cache/logmel data.feature.kind=logmel \
    data.num_workers=8
done
```

Defaults include Adam learning rate 2e-4, batch size 32, at most 20 epochs, and early-stopping patience 3 on ASVspoof development EER.

## 4. Single-teacher KD

Run these only after the required same-seed centralized MFCC teachers exist.

```bash
for PAIR in \
  kd_r50_to_r18:resnet18:resnet50 \
  kd_vit_to_r18:resnet18:vit_b_16 \
  kd_vit_to_r50:resnet50:vit_b_16; do
  IFS=: read -r EXP STUDENT TEACHER <<< "$PAIR"
  for S in 42 43 44; do
    "$PY" scripts/train_kd.py \
      exp_name="$EXP" model.name="$STUDENT" seed="$S" \
      "kd.teacher_models=[$TEACHER]" \
      "kd.teacher_ckpts=[results/centralized_mfcc/${TEACHER}_seed${S}.pt]" \
      data.features_dir=features_cache/mfcc data.feature.kind=mfcc \
      data.num_workers=8
  done
done
```

Temperature defaults to 4 and distillation alpha to 0.5.

## 5. Multi-teacher KD

All nine same-seed centralized MFCC checkpoints are prerequisites. The three aggregation rules are `uniform`, `entropy`, and `fixed`.

```bash
for A in uniform entropy fixed; do
  for M in resnet18 resnet50; do
    for S in 42 43 44; do
      EXTRA=()
      if [ "$A" = fixed ]; then
        W=$("$PY" scripts/teacher_weights.py --seed "$S")
        EXTRA=("kd.teacher_weights=$W")
      fi
      "$PY" scripts/train_kd.py \
        exp_name="mtkd_$A" model.name="$M" seed="$S" \
        kd.aggregation="$A" \
        "kd.teacher_models=[resnet18,resnet50,vit_b_16]" \
        "kd.teacher_ckpts=[results/centralized_mfcc/resnet18_seed${S}.pt,results/centralized_mfcc/resnet50_seed${S}.pt,results/centralized_mfcc/vit_b_16_seed${S}.pt]" \
        "${EXTRA[@]}" \
        data.features_dir=features_cache/mfcc data.feature.kind=mfcc \
        data.num_workers=8
    done
  done
done
```

Fixed weights are softmax of negative same-seed development EER divided by 0.05. They are secondary results and are not part of the final short-paper KD table.

## 6. Plain federated MFCC experiments

ResNet-50 uses the training seed as the partition seed. ResNet-18 pins `partition_seed=42`.

```bash
for P in iid dirichlet by_speaker by_attack; do
  for S in 42 43 44; do
    "$PY" scripts/run_federated.py \
      exp_name=fl_r50 fed.mode=fl fed.strategy=fedavg \
      fed.partition="$P" fed.alpha=0.5 \
      model.name=resnet50 seed="$S" \
      data.features_dir=features_cache/mfcc data.feature.kind=mfcc \
      data.num_workers=8
  done
done

for P in by_attack dirichlet; do
  for S in 42 43 44; do
    "$PY" scripts/run_federated.py \
      exp_name=fl_r18 fed.mode=fl fed.strategy=fedavg \
      fed.partition="$P" fed.partition_seed=42 fed.alpha=0.5 \
      model.name=resnet18 seed="$S" \
      data.features_dir=features_cache/mfcc data.feature.kind=mfcc \
      data.num_workers=8
  done
done
```

FedProx was first probed at seed 42 with several coefficients. Only mu 0.001 was retained for all three seeds.

```bash
for MU in 0.001 0.01 0.1; do
  "$PY" scripts/run_federated.py \
    exp_name="fl_prox_mu$MU" fed.mode=fl fed.strategy=fedprox \
    fed.fedprox_mu="$MU" fed.partition=by_attack \
    model.name=resnet50 seed=42 \
    data.features_dir=features_cache/mfcc data.feature.kind=mfcc \
    data.num_workers=8
done

for S in 43 44; do
  "$PY" scripts/run_federated.py \
    exp_name=fl_prox_mu0.001 fed.mode=fl fed.strategy=fedprox \
    fed.fedprox_mu=0.001 fed.partition=by_attack \
    model.name=resnet50 seed="$S" \
    data.features_dir=features_cache/mfcc data.feature.kind=mfcc \
    data.num_workers=8
done

for S in 42 43 44; do
  "$PY" scripts/run_federated.py \
    exp_name=fl_avgm fed.mode=fl fed.strategy=fedavgm \
    fed.server_momentum=0.9 fed.partition=by_attack \
    model.name=resnet50 seed="$S" \
    data.features_dir=features_cache/mfcc data.feature.kind=mfcc \
    data.num_workers=8
done
```

Mu 0.001 was selected using seed-42 final-round development EER. The alternative mu runs remain one-seed development probes.

## 7. Plain federated log-mel experiments

```bash
for S in 42 43 44; do
  "$PY" scripts/run_federated.py \
    exp_name=fl_r50_logmel fed.mode=fl fed.strategy=fedavg \
    fed.partition=by_attack model.name=resnet50 seed="$S" \
    data.features_dir=features_cache/logmel data.feature.kind=logmel \
    data.num_workers=8
done

for S in 42 43 44; do
  "$PY" scripts/run_federated.py \
    exp_name=fl_r18_logmel fed.mode=fl fed.strategy=fedavg \
    fed.partition=by_attack fed.partition_seed=42 \
    model.name=resnet18 seed="$S" \
    data.features_dir=features_cache/logmel data.feature.kind=logmel \
    data.num_workers=8
done
```

## 8. Local-teacher federated KD

Keep these loops sequential. Seed 42 trains and caches four local teachers per partition. Seeds 43 and 44 reuse those exact teachers. MFCC and log-mel caches must remain separate.

```bash
for P in by_attack dirichlet; do
  for S in 42 43 44; do
    "$PY" scripts/run_federated.py \
      exp_name=flkd_r18 fed.mode=fl_kd fed.strategy=fedavg \
      fed.partition="$P" fed.partition_seed=42 \
      fed.teacher_model=resnet50 fed.teacher_epochs=20 \
      fed.teacher_cache="results/flkd_r18/teachers_${P}_pseed42_r50_e20_k4_a0.5" \
      model.name=resnet18 seed="$S" \
      data.features_dir=features_cache/mfcc data.feature.kind=mfcc \
      data.num_workers=8
  done
done

for S in 42 43 44; do
  "$PY" scripts/run_federated.py \
    exp_name=flkd_r18_logmel fed.mode=fl_kd fed.strategy=fedavg \
    fed.partition=by_attack fed.partition_seed=42 \
    fed.teacher_model=resnet50 fed.teacher_epochs=20 \
    fed.teacher_cache="results/flkd_r18_logmel/teachers_by_attack_pseed42_r50_e20_k4_a0.5" \
    model.name=resnet18 seed="$S" \
    data.features_dir=features_cache/logmel data.feature.kind=logmel \
    data.num_workers=8
done
```

Avoid concurrent first runs that share one teacher cache. Reuse requires the same teacher architecture and epochs, feature settings, client count, partition scheme and seed, Dirichlet alpha, and ordered client-to-manifest-row mapping. Delete the cache if any of these change. The cache paths above encode ResNet-50, 20 epochs, four clients, and alpha 0.5 to make accidental reuse less likely.

For an exact seed-42 reproduction, start with an empty teacher cache. If a seed-42 attempt is interrupted, delete its partial cache and restart seed 42. Loading a populated cache skips teacher-training random draws and can change the student's initialization and data shuffling.

Teacher checkpoints are local-only and are not included in the release.

## 9. Clipping-and-noise utility ablation

The retained runs use clip norm 10 and noise-to-clip ratios 0, 0.1, 0.5, and 1.0. The partition seed equals the training seed.

```bash
for S in 42 43 44; do
  "$PY" scripts/run_federated.py \
    exp_name=dp_clip10_sigma0 fed.mode=fl fed.strategy=fedavg \
    fed.partition=by_attack model.name=resnet50 seed="$S" \
    fed.dp_clip=10.0 fed.dp_sigma=0 \
    data.features_dir=features_cache/mfcc data.feature.kind=mfcc \
    data.num_workers=8
done

for NS in 0.1 0.5 1.0; do
  for S in 42 43 44; do
    "$PY" scripts/run_federated.py \
      exp_name="dp_clip10_ns$NS" fed.mode=fl fed.strategy=fedavg \
      fed.partition=by_attack model.name=resnet50 seed="$S" \
      fed.dp_clip=10.0 fed.dp_sigma="$NS" \
      data.features_dir=features_cache/mfcc data.feature.kind=mfcc \
      data.num_workers=8
  done
done
```

This is a utility ablation with no epsilon/delta privacy guarantee. The old `dp_clip10_sigma0.01` directory used superseded per-element noise semantics and is intentionally excluded.

## 10. Paper table mapping

Use `make tables-dev` for development-selected metrics and `make tables` for final-round metrics, then select the appropriate rows.

| Short-paper item | Source directories |
|---|---|
| Table 1, selected overview | `centralized_logmel`, `kd_vit_to_r50`, `fl_r50_logmel`, `flkd_r18_logmel` |
| Table 2, centralized comparison | `centralized_mfcc`, `centralized_lfcc`, `centralized_logmel` |
| Table 3, KD on MFCC | `centralized_mfcc`, `kd_r50_to_r18`, `kd_vit_to_r18`, `kd_vit_to_r50`, `mtkd_uniform`, `mtkd_entropy` |
| Table 4, MFCC federation | `fl_r50`, `fl_prox_mu0.001`, `fl_avgm` |
| Table 5, deployment pipeline | `centralized_logmel`, `fl_r50_logmel`, `fl_r18_logmel`, `flkd_r18_logmel`, `flkd_r18` |
| Table 6, clipping/noise | `fl_r50`, `dp_clip10_sigma0`, `dp_clip10_ns0.1`, `dp_clip10_ns0.5`, `dp_clip10_ns1.0` |
| Table 7, prior-work context | Local rows come from Tables 2 and 5. Prior rows come from the cited publications, not tracked JSON. |
| Table 8, speaker sensitivity | Six `compare_scores.py` calls below on retained final-round federated scores and development-selected centralized/KD scores. |

Communication metadata can be printed with:

```bash
"$PY" scripts/comm_table.py \
  results/fl_r50_logmel results/fl_r18_logmel \
  results/flkd_r18_logmel results/flkd_r18
```

The `state(M)` column is inferred from all shared model-state elements, including buffers. It is not the trainable parameter count. Use centralized JSON `n_parameters` for trainable parameters. Communication is calculated from tensor sizes, not measured on the wire. Teacher compute and total training cost are not included.

## 11. Speaker-cluster analysis

Generate the complete In-the-Wild manifest before running these comparisons, and complete Section 12 after any retraining before running this analysis. The manifest must contain `path,label,speaker,attack,split` columns in the original metadata order, with 31,779 rows and 54 speakers.

The original manifest SHA-256, `e1f222b9363192467ea6614883553226c84fc399395b73bded2ba7d388cc88f7`, depends on the local audio root path and is recorded for provenance only. For a rebuilt manifest, verify the row count, speaker count, and exact label alignment, then compare the SHA-256 of the ordered `basename,label,speaker,attack,split` rows, where basename is the relative audio filename: `c365ea193953ce0aca78fc2a3be8c7b1ad7b48bc5da047963451bd85967110fb`.

Verify a rebuilt manifest with:

```bash
"$PY" - <<'PY'
import csv
import hashlib
import pathlib

with open("data/manifests/in_the_wild.csv", encoding="utf-8") as handle:
    rows = [row for row in csv.DictReader(handle) if row["split"] == "eval"]
payload = "".join(
    f"{pathlib.PurePosixPath(row['path'].replace('\\', '/')).name},{row['label']},{row['speaker']},{row['attack']},{row['split']}\n"
    for row in rows
).encode()
print(len(rows), len({row["speaker"] for row in rows}), hashlib.sha256(payload).hexdigest())
PY
```

Expected output: `31779 54 c365ea193953ce0aca78fc2a3be8c7b1ad7b48bc5da047963451bd85967110fb`.

Every score vector must align exactly with the manifest's labels. Missing audio can break that alignment. Retained NPZ files contain no utterance identifiers, so this verifies class order only and cannot independently prove exact trial identity. For new score archives, record relative trial identifiers and require exact ordered equality across methods and the manifest.

```bash
speaker_cmp() {
  "$PY" scripts/compare_scores.py \
    --a "$1" --b "$2" \
    --split out_domain --metric eer \
    --n-boot 1000 --seed 0 \
    --bootstrap-unit speaker \
    --manifest data/manifests/in_the_wild.csv
}

speaker_cmp results/centralized_mfcc/resnet18 \
  results/flkd_r18/resnet18_fl_kd_by_attack
speaker_cmp results/fl_r18/resnet18_fl_by_attack \
  results/flkd_r18/resnet18_fl_kd_by_attack
speaker_cmp results/mtkd_uniform/resnet18 \
  results/mtkd_entropy/resnet18
speaker_cmp results/centralized_mfcc/resnet18 \
  results/centralized_logmel/resnet18
speaker_cmp results/centralized_logmel/resnet50 \
  results/fl_r50_logmel/resnet50_fl_by_attack
speaker_cmp results/fl_r18_logmel/resnet18_fl_by_attack \
  results/flkd_r18_logmel/resnet18_fl_kd_by_attack
```

Positive delta A minus B means method B has lower EER. These intervals use final-round federated scores and development-selected centralized/KD scores. They do not describe development-selected federated rounds or three-seed aggregate means. Centralized/KD comparisons use the same development-selected checkpoints as their per-run JSON metrics. They do not test population-level algorithm superiority.

[results/analysis/paired_bootstrap.txt](../results/analysis/paired_bootstrap.txt) is a **superseded trial-level analysis; do not use it for paper claims**. Trial resampling ignores within-speaker dependence. Use [results/analysis/paired_bootstrap_speaker.txt](../results/analysis/paired_bootstrap_speaker.txt), the corrected speaker-cluster analysis used in the paper.

## 12. Optional score regeneration and exploratory grid

Final-model score files can be regenerated from ignored checkpoints, manifests, and feature caches:

```bash
"$PY" scripts/rescore_checkpoints.py results/*
```

The script skips a run only when both tagged NPZ files exist. Otherwise, it writes both files. After retraining, move retained run JSON and NPZ files to a backup outside the repository before running this command so the new checkpoints replace the retained reference scores. Complete this step before Section 11.

Federated runs save final-round checkpoints only. Development-selected federated checkpoints are unavailable, so final-round score analyses cannot be regenerated as development-selected analyses.

The nine temperature/alpha grid cells are exploratory and use only seed 42:

```bash
for T in 2 4 6; do
  for A in 0.3 0.5 0.7; do
    "$PY" scripts/train_kd.py \
      exp_name="kd_grid_T${T}_a${A}" \
      model.name=resnet18 seed=42 \
      kd.temperature="$T" kd.alpha="$A" \
      "kd.teacher_models=[resnet50]" \
      "kd.teacher_ckpts=[results/centralized_mfcc/resnet50_seed42.pt]" \
      data.features_dir=features_cache/mfcc data.feature.kind=mfcc \
      data.num_workers=8
  done
done
```

Do not aggregate these cells or the alternative FedProx probes as three-seed evidence.
