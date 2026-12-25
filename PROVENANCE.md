# Provenance and reproduction limits

## What is established

- The release contains 32 canonical three-seed configurations, covering 96 runs, plus 11 one-seed exploratory probes and 214 retained NPZ score archives.
- Canonical aggregate tables were regenerated from the retained JSON files and checked for the expected 32 configurations and 96 runs.
- Retained score-file references resolve to existing tagged NPZ files.
- Independent analysis verified the speaker-report values from the retained NPZ arrays. Small numerical differences from stored JSON metrics are documented in `results/README.md`.
- Validation of this corrected source includes 80 CPU tests, 108 score-link checks, 214 NPZ schema checks, 27 Markdown Bash-block checks, and a wheel build.

## What is not established

The original run JSON files do not record a source revision, dependency fingerprint, or complete runtime fingerprint. The public repository begins with a clean snapshot, so it cannot prove that one exact source revision produced every retained run.

The retained results are therefore historical artifacts from the original HPC experiments. The public source includes later analysis, documentation, metadata, and validation corrections. Full training commands are a reference reproduction procedure, not a guarantee of bit-identical results across systems or a certified mapping from this public revision to every historical run.

## Safe reproduction workflow

- Use JSON-only aggregation to inspect or regenerate the historical tables.
- Keep historical `results/` outside the writable output root for new training.
- Regenerate complete three-seed configurations before making new comparisons.
- For new runs, record the source commit, Python and package versions, dataset versions, manifest checksums, hardware, and command lines.
- Treat final-round federated scores and development-selected centralized/KD scores as separate evidence sources, with the additional partition and teacher conditions described in `results/README.md`.

These limitations do not change any retained metric or score array.
