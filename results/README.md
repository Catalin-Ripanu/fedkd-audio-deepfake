# Result files and provenance

This directory contains per-run metrics and retained score vectors. Raw audio, feature caches, and model checkpoints are not included. These are historical artifacts; exact source-revision provenance is not recorded for every run. See [PROVENANCE.md](../PROVENANCE.md) for the reproduction boundary.

Result data have separate dataset-derived terms. ASVspoof-derived portions use the ODC Attribution License, and In-the-Wild-derived portions use CC BY-NC 4.0. See [LICENSE-RESULTS.md](../LICENSE-RESULTS.md) for attribution and redistribution requirements.

## File formats

- `results/<experiment>/<tag>_seed<42|43|44>.json`: run configuration and metrics.
- `results/<experiment>/<tag>_seed<seed>_scores_<split>.npz`: NumPy arrays named `scores` and `labels` for the retained evaluation scores. They contain no utterance identifiers, so label equality verifies class order only, not exact trial identity. New score-generation workflows should record relative trial identifiers and require exact ordered equality across methods and the manifest.
- Centralized and KD JSON files store their selected-checkpoint metrics under `metrics`.
- Federated JSON files store per-round metrics under `round_metrics`.
- Labels are 0 for bona-fide and 1 for spoof. Scores are P(spoof).

Per-run `eer_ci95` fields are trial-level percentile intervals for each fixed score vector. They ignore speaker clustering and training-seed variability. The corrected speaker-cluster report is the relevant released speaker-sensitivity analysis for In-the-Wild.

Tagged NPZ files were rescored from saved checkpoints. Small numerical differences from stored JSON metrics can remain across hardware and library versions; the rescore check warns above 0.1 percentage point without forcing exact equality. Paired reports use NPZ-derived values.

Use `scripts/aggregate_results.py` to regenerate mean and sample-standard-deviation rows. For the paper's development-selected federated values, pass `--select-round dev`. The default `final` mode uses the last round. Final-round federated score files and development-selected centralized/KD score files support score-based analyses and are a separate evidence source from development-selected table cells.

## Main three-seed experiment families

The following directories contain three-seed results used by the paper or its supporting analyses:

- `centralized_mfcc`, `centralized_lfcc`, `centralized_logmel`
- `kd_r50_to_r18`, `kd_vit_to_r18`, `kd_vit_to_r50`, `mtkd_uniform`, `mtkd_entropy`
- `fl_r50`, `fl_r18`, `fl_r50_logmel`, `fl_r18_logmel`
- `flkd_r18`, `flkd_r18_logmel`, `fl_prox_mu0.001`, `fl_avgm`
- `dp_clip10_sigma0`, `dp_clip10_ns0.1`, `dp_clip10_ns0.5`, `dp_clip10_ns1.0`

`mtkd_fixed` contains a separate three-seed development-EER-weighting experiment. It is retained as secondary evidence, although it is not part of the final short-paper tables. Together, these 21 canonical directories cover 32 configurations and 96 three-seed runs.

## Exploratory and development-only runs

- `kd_grid_T*` directories contain one-seed temperature/alpha probes. They are not three-seed sensitivity evidence.
- `fl_prox_mu0.01` and `fl_prox_mu0.1` contain one-seed development probes for the proximal coefficient. The final FedProx comparison uses `fl_prox_mu0.001`.

Do not mix these directories with the main three-seed rows when writing new claims.

Seed-spread scope differs by family. ResNet-50 federated runs vary the partition seed with the training seed. ResNet-18 FL uses one fixed partition (`partition_seed=42`), and FLKD additionally reuses one fixed set of seed-42 local teachers. Their standard deviations are conditional on those fixed choices, not end-to-end training variability, and should not be compared directly as stability measures with ResNet-50 runs whose partitions vary.

## Analysis outputs

- `analysis/tables_dev_round.txt`: aggregate output with development-selected federated rounds.
- `analysis/tables_final_round.txt`: aggregate output with final federated rounds.
- [analysis/paired_bootstrap.txt](analysis/paired_bootstrap.txt): **superseded trial-level analysis; do not use for paper claims**. Trial resampling ignores within-speaker dependence.
- [analysis/paired_bootstrap_speaker.txt](analysis/paired_bootstrap_speaker.txt): the corrected speaker-cluster analysis used in the paper, on retained final-round federated score vectors and development-selected centralized/KD score vectors. The manifest path is relative, and its original SHA-256 is recorded for provenance.

Speaker-cluster intervals describe sensitivity of fixed score files to the 54 In-the-Wild speakers. They do not describe development-selected federated rounds or three-seed aggregate means. Centralized/KD comparisons use the same development-selected checkpoints as their per-run JSON metrics. They do not test population-level algorithm superiority.

The original manifest SHA-256 depends on the local audio root path and is provenance only. For a rebuilt manifest, verify the 31,779 rows and 54 speakers, check exact label alignment with every score vector, and compare the SHA-256 of the ordered `basename,label,speaker,attack,split` rows, where basename is the relative audio filename: `c365ea193953ce0aca78fc2a3be8c7b1ad7b48bc5da047963451bd85967110fb`.

## Regeneration without audio or a GPU

```bash
make -s tables PY=python3 > results/analysis/tables_final_round.txt
make -s tables-dev PY=python3 > results/analysis/tables_dev_round.txt
```

The Makefile allowlist excludes one-seed probes from these canonical aggregates. The score-based bootstrap analyses additionally require the In-the-Wild manifest produced by `scripts/prepare_itw.py`. Dataset audio and metadata files are not redistributed here; derived labels in score archives are covered by [LICENSE-RESULTS.md](../LICENSE-RESULTS.md).

The superseded `dp_clip10_sigma0.01` run and two legacy untagged score archives were removed from the release to avoid confusion with the final protocol.
