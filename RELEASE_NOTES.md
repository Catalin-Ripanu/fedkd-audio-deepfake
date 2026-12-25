# Release 0.1.4

## Release contents

- Centralized, KD, federated, and local-teacher FL code.
- Per-run JSON metrics and retained score archives for 32 canonical three-seed configurations, covering 96 runs.
- Clearly labelled one-seed exploratory probes.
- Canonical final-round and development-selected aggregate tables.
- The superseded trial-level report, retained for history, and the corrected speaker-cluster analysis used in the paper.
- Official dataset preparation commands and a full reproduction guide.
- MIT software license, separate result-data license notices, corrected contributor attribution, and software citation metadata.

Start with the [quickstart in README.md](README.md), then read [results/README.md](results/README.md), [docs/REPRODUCING.md](docs/REPRODUCING.md), [LICENSE-RESULTS.md](LICENSE-RESULTS.md), [PROVENANCE.md](PROVENANCE.md), and [NOTICE](NOTICE).

## Attribution correction

Cătălin-Alexandru Rîpanu is the sole software author listed in `LICENSE`, `pyproject.toml`, and `CITATION.cff`. See [NOTICE](NOTICE) for the research contributions of Iulian-Marius Tăiatu, Andrei-Cătălin Poață, and Mircea Timpuriu.

Versions 0.1.0, 0.1.1, 0.1.2, and 0.1.3 remain available as historical artifacts. Version 0.1.4 supersedes their author metadata and does not rewrite public history.

## Release provenance

Original run JSON files do not record source revisions or complete runtime fingerprints. Retained results are historical artifacts, and full training commands are a reference procedure rather than a guarantee of bit-identical output from this public revision. See [PROVENANCE.md](PROVENANCE.md).

No raw audio, model checkpoints, submodules, symbolic links, or Git LFS objects are included.

## Earlier releases: 0.1.1

These corrections from 0.1.1 are retained for their behavioral and provenance value:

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
