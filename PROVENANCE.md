# Provenance and reproduction limits

## What is established

- The release contains 32 canonical three-seed configurations, covering 96 runs, plus 11 one-seed exploratory probes and 214 retained NPZ score archives.
- Canonical aggregate tables were regenerated from the retained JSON files and checked for the expected 32 configurations and 96 runs.
- Retained score-file references resolve to existing tagged NPZ files.
- Recomputation from the retained NPZ arrays reproduced the speaker-report values. Small numerical differences from stored JSON metrics are documented in [results/README.md](results/README.md).

## What is not established

The original run JSON files do not record a source revision, dependency fingerprint, or complete runtime fingerprint. The public repository begins with a clean snapshot, so it cannot prove that one exact source revision produced every retained run.

The retained results are therefore historical artifacts from the original HPC experiments. The public source includes later analysis, documentation, metadata, and validation corrections. Full training commands are a reference reproduction procedure, not a guarantee of bit-identical results across systems or a certified mapping from this public revision to every historical run.

## Inspect retained results

Use JSON-only aggregation to inspect or regenerate the historical tables. These commands need no audio or GPU:

```bash
make tables PY=python3
make tables-dev PY=python3
```

## Run new experiments

- Keep historical `results/` outside the writable output root for new training.
- Regenerate complete three-seed configurations before making new comparisons.
- For new runs, record the source commit, Python and package versions, dataset versions, manifest checksums, hardware, and command lines.
- Follow the training and rescore order in [docs/REPRODUCING.md](docs/REPRODUCING.md).

## Interpret score analyses

Paired analyses combine final-round federated scores with development-selected centralized/KD scores. Development-selected federated table cells are a different evidence source. See [results/README.md](results/README.md) for the partition and teacher conditions that limit seed-spread interpretation.

These limitations do not change any retained metric or score array.
