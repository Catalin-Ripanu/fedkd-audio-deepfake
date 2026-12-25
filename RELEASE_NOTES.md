# Release 0.1.0

## Release contents

- Centralized, KD, federated, and local-teacher FL code with synthetic CPU tests.
- Per-run JSON metrics and retained score archives for 32 canonical three-seed configurations, covering 96 runs.
- Clearly labelled one-seed exploratory probes.
- Canonical final-round and development-selected aggregate tables.
- Trial-level and corrected speaker-cluster paired analyses.
- Official dataset preparation commands and a full reproduction guide.
- MIT license, aligned three-contributor attribution, and software citation metadata.

## Cleanup in this release

- Removed the personal dataset-sharing link and stale paper metadata.
- Removed the superseded `dp_clip10_sigma0.01` run, two legacy untagged score archives, and the failed `build.out` log.
- Regenerated canonical tables without one-seed probes or obsolete results.
- Sanitized local manifest paths and removed environment-warning residue from analysis text.
- Added defensive ignore rules for credentials, internal documents, manuscript folders, and generated artifacts.
- Made the Makefile Python default portable and pinned the validated environment.
- Clarified shared model-state element counts versus trainable parameter counts.
- Included the reviewed speaker-bootstrap implementation, tests, and sanitized report.

## Validation

- 76 CPU tests passed in the quantum environment, with one existing PyTorch warning.
- Python wheel build succeeded.
- Source, scripts, and tests passed byte compilation.
- Canonical aggregation verified 32 configurations and 96 runs, with three seeds for every configuration.
- Canonical table diffs contain only removal of one-seed probes and the obsolete DP row.

See `docs/REPRODUCING.md` and `results/README.md` for usage and evidence provenance.

## Release provenance

This repository starts from a clean snapshot of the validated research release. Internal development history remains in a separate private archive and is not included here.

All 214 retained NPZ archives were checked before publication. They contain only one-dimensional `scores` and `labels` arrays of equal length, with finite probabilities and binary labels. No raw audio, model checkpoints, submodules, symbolic links, or Git LFS objects are included.
