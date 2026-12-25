# FedKD Audio Deepfake Detection

Code and retained results for the ICAART 2027 short paper **“Combining Federated Learning and Knowledge Distillation for Audio Deepfake Detection: A Study across Different Corpora.”**

The repository compares MFCC, LFCC, and log-mel inputs, centralized and multi-teacher knowledge distillation, federated learning under several client partitions, and local-teacher federated distillation. Experiments use ASVspoof 2019 LA for training and in-domain evaluation, and the full In-the-Wild corpus for out-of-domain evaluation.

The findings are exploratory: In-the-Wild results guided later design choices, so it is an adaptively reused evaluation corpus. Keeping audio on clients is not a formal privacy guarantee. Read the paper and [results/README.md](results/README.md) before treating any row as new evidence.

## Quickstart: regenerate tables without audio or a GPU

Create the environment, or use an existing Python 3.12 environment:

```bash
conda env create -f environment.yml
conda activate fedkd-add
python -m pip install -e ".[dev]"
```

Regenerate all aggregate rows from the committed JSON files:

```bash
make tables PY=python3
make tables-dev PY=python3
```

The first command uses final federated rounds. The second selects the lowest-development-EER round independently for each seed and federated JSON file, matching the paper's development-selected tables. Both commands use an explicit allowlist of 21 canonical experiment directories, covering 32 configurations and 96 three-seed runs. They need no audio, model checkpoints, or GPU. See [results/README.md](results/README.md) for final versus exploratory runs and score-file provenance.

## Full reproduction

The retained results are historical artifacts. Original run JSON files do not record a source revision or complete runtime fingerprint, so this public revision cannot be certified as the exact producer of every historical run. Full training commands are a reference reproduction procedure, not a guarantee of bit-identical results. See [PROVENANCE.md](PROVENANCE.md) for this boundary and for JSON-only checks that are directly verified.

Full training requires the original datasets, feature generation, pretrained ImageNet weights, and suitable GPU time. Checkpoints are not included, so this release does not provide out-of-box inference on new audio.

See [docs/REPRODUCING.md](docs/REPRODUCING.md) for experiment commands, teacher dependencies, seeds, manifests, and analysis steps. Install the PyTorch build appropriate for your platform if the pinned generic package does not match your CUDA setup.

## Official dataset sources

Dataset audio and metadata files are not redistributed in this repository. Score archives include derived binary label arrays from both corpora, with separate terms described in [LICENSE-RESULTS.md](LICENSE-RESULTS.md).

- [ASVspoof 2019](https://datashare.ed.ac.uk/handle/10283/3336): use the LA training, development, evaluation, and protocol files.
- [In-the-Wild](https://deepfake-total.com/in_the_wild): use the released audio and metadata from Müller et al. (2022).

After downloading and extracting them, build manifests with paths appropriate for your machine:

```bash
python3 scripts/prepare_asvspoof.py \
  --root /path/to/ASVspoof2019_LA \
  --out data/manifests/asvspoof_la.csv

python3 scripts/prepare_itw.py \
  --root /path/to/in_the_wild \
  --out data/manifests/in_the_wild.csv
```

Expected counts are 25,380 ASVspoof training, 24,844 development, and 71,237 evaluation recordings, plus 31,779 In-the-Wild utterances. In-the-Wild is evaluation-only and must not be used for training or early stopping.

## Repository layout

```text
configs/          experiment configuration
src/fedkd_add/    data, models, losses, metrics, training, and federation
scripts/          data preparation, training, evaluation, and analysis
tests/            synthetic validation tests
results/          per-run JSON metrics, retained score archives, and analysis outputs
docs/             reproduction instructions
```

## Metrics and selection conventions

Labels are 0 for bona-fide and 1 for spoof. Scores are P(spoof). EER is computed from the ROC curve with linear interpolation at the crossing. Main experimental claims use seeds 42, 43, and 44 and report mean and sample standard deviation.

Centralized and KD checkpoints are selected on ASVspoof development EER. In federated tables, `tables-dev` selects the lowest-development-EER round independently for each seed and federated JSON file; `tables` uses the final round. FedProx mu=0.001 was selected once using seed-42 final-round development EER. Later design choices were influenced by In-the-Wild results, as disclosed above.

## Citation

Cătălin-Alexandru Rîpanu is the software author. See [NOTICE](NOTICE) for the research contributions of Iulian-Marius Tăiatu, Andrei-Cătălin Poață, and Mircea Timpuriu, and see [CITATION.cff](CITATION.cff) for software citation metadata.

This work builds on the master's dissertation of Iulian-Marius Tăiatu:

> Tăiatu, I.-M. (2026). *Generalized Audio Deepfake Detection Using Federated Knowledge Distillation*. Master's dissertation, National University of Science and Technology POLITEHNICA Bucharest, Faculty of Automatic Control and Computers, Computer Science and Engineering Department.

The associated paper authors are Cătălin-Alexandru Rîpanu, Iulian-Marius Tăiatu, Mircea Timpuriu, Dumitru-Clementin Cercel, and Florin Pop:

> Rîpanu, C.-A., Tăiatu, I.-M., Timpuriu, M., Cercel, D.-C., and Pop, F. (2027). Combining Federated Learning and Knowledge Distillation for Audio Deepfake Detection: A Study across Different Corpora. ICAART 2027, accepted short paper.

## License

Code is released under the MIT License; see [LICENSE](LICENSE). Result data have separate dataset-derived terms and attribution requirements, including the ODC Attribution License for ASVspoof-derived content and CC BY-NC 4.0 for In-the-Wild-derived content. See [LICENSE-RESULTS.md](LICENSE-RESULTS.md) before redistributing results or using them commercially. The repository layout follows common research-code conventions inspired by the [ashleve/lightning-hydra-template](https://github.com/ashleve/lightning-hydra-template).
