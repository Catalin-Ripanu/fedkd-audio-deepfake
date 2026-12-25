"""fedkd_add: Federated Knowledge Distillation for Audio Deepfake Detection.

Code accompanying the audio deepfake detection study. The package is organized as:

- data:      manifest building, feature extraction (MFCC/LFCC/log-mel), datasets,
             federated client partitioning (IID / Dirichlet / speaker / attack).
- models:    image-backbone classifiers (ResNet-18/50, ViT-B/16) adapted to
             single-channel time-frequency inputs.
- losses:    knowledge-distillation losses (single-, multi-teacher, adaptive).
- metrics:   ROC-based EER, AUROC, balanced accuracy, bootstrap CIs.
- engine:    generic train / evaluate loops (also used by federated clients).
- federated: pure-PyTorch federated simulator (FedAvg / FedProx / FL-KD).
"""

__version__ = "0.1.4"
