# Release 0.1.2

## Attribution correction

Cătălin-Alexandru Rîpanu is the sole software author listed in `LICENSE`, `pyproject.toml`, and `CITATION.cff`.

Iulian-Marius Tăiatu and Andrei-Cătălin Poață contributed research ideas, intuition, and figures. They are not listed as software authors in this release. See `NOTICE` for the distinction between software authorship, research contributions, thesis provenance, and the five paper authors.

Versions 0.1.0 and 0.1.1 remain available as historical artifacts. Version 0.1.2 supersedes their author metadata and does not rewrite public history.

## Release contents

- Centralized, KD, federated, and local-teacher FL code with synthetic CPU tests.
- Per-run JSON metrics and retained score archives for 32 canonical three-seed configurations, covering 96 runs.
- Clearly labelled one-seed exploratory probes.
- Canonical final-round and development-selected aggregate tables.
- Trial-level and corrected speaker-cluster paired analyses.
- Official dataset preparation commands and a full reproduction guide.
- MIT software license, separate result-data license notices, corrected contributor attribution, and software citation metadata.

## Final review corrections retained from 0.1.1

- Clarified training and rescore order to prevent mixing new centralized scores with retained federated scores.
- Documented exact rescore skip behavior and the need to back up retained results before retraining.
- Added `LICENSE-RESULTS.md` for derived labels, original scores, metrics, attribution, and noncommercial conditions.
- Added a path-independent `basename,label,speaker,attack,split` manifest checksum for verification after rebuilding.
- Added the complete dissertation reference and the five-author paper reference to citation metadata.
- Removed a nonexistent confidence-gating claim and stale internal-document references.
- Repaired all 18 stale MFCC score-file references without changing metrics.
- Added explicit validation for dataset labels and federated mode/strategy values.
- Marked the historical trial-level report as superseded and corrected zero-tail bootstrap bounds.
- Clarified conditional seed-spread scope, trial-identity limits, result provenance, and rescore tolerances.
- Replaced privacy-preserving figure labels with accurate audio-locality wording.
- Added a working `features` target and explicit cache-concurrency and clean-restart instructions.

## Validation

- 82 CPU tests passed in a Python 3.12 environment, with one existing PyTorch warning.
- Canonical aggregation verified 32 configurations and 96 runs, with three seeds for every configuration.
- All 27 Markdown Bash blocks passed syntax checks.
- Python wheel `fedkd_add-0.1.2-py3-none-any.whl` built successfully.
- `CITATION.cff` validates against the official CFF 1.2 schema.
- All 214 retained NPZ archives contain only one-dimensional `scores` and `labels` arrays of equal length, with finite probabilities and binary labels.
- All 108 score-file references resolve to existing files.

See `docs/REPRODUCING.md`, `results/README.md`, `LICENSE-RESULTS.md`, and `NOTICE` for usage, evidence provenance, result-data terms, and attribution.

## Release provenance

Original run JSON files do not record source revisions or complete runtime fingerprints. Retained results are historical artifacts, and full training commands are a reference procedure rather than a guarantee of bit-identical output from this public revision. See `PROVENANCE.md`.

No raw audio, model checkpoints, submodules, symbolic links, or Git LFS objects are included.
