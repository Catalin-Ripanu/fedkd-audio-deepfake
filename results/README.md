# Result files and provenance

This directory contains per-run metrics and retained score vectors. Raw audio, feature caches, and model checkpoints are not included.

## File formats

- `results/<experiment>/<tag>_seed<42|43|44>.json`: run configuration and metrics.
- `results/<experiment>/<tag>_seed<seed>_scores_<split>.npz`: NumPy arrays named `scores` and `labels` for the retained evaluation scores.
- Centralized and KD JSON files store their selected-checkpoint metrics under `metrics`.
- Federated JSON files store per-round metrics under `round_metrics`.
- Labels are 0 for bona-fide and 1 for spoof. Scores are P(spoof).

Use `scripts/aggregate_results.py` to regenerate mean and sample-standard-deviation rows. For the paper's development-selected federated values, pass `--select-round dev`. The default `final` mode uses the last round. Final-round score files support score-based analyses and are a separate evidence source from development-selected table cells.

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

## Analysis outputs

- `analysis/tables_dev_round.txt`: aggregate output with development-selected federated rounds.
- `analysis/tables_final_round.txt`: aggregate output with final federated rounds.
- `analysis/paired_bootstrap.txt`: earlier trial-level paired bootstrap analysis.
- `analysis/paired_bootstrap_speaker.txt`: paired speaker-cluster analysis on retained final-round score vectors. The manifest path is relative, and its SHA-256 is recorded in the report.

Speaker-cluster intervals describe sensitivity of fixed score files to the 54 In-the-Wild speakers. They do not test population-level algorithm superiority and are not intervals for development-selected table cells.

## Regeneration without audio or a GPU

```bash
make -s tables PY=python3 > results/analysis/tables_final_round.txt
make -s tables-dev PY=python3 > results/analysis/tables_dev_round.txt
```

The Makefile allowlist excludes one-seed probes from these canonical aggregates. The score-based bootstrap analyses additionally require the In-the-Wild manifest produced by `scripts/prepare_itw.py`. Dataset audio is not redistributed here.

The superseded `dp_clip10_sigma0.01` run and two legacy untagged score archives were removed from the release to avoid confusion with the final protocol.
