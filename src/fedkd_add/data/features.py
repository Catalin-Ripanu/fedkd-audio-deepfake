"""Time-frequency feature extraction for audio deepfake detection.

The dissertation used 40-coefficient MFCCs (16 kHz, hop 512) rendered as
single-channel images. Two under-specified details in the dissertation are made
explicit and configurable here, because both materially affect results and
reviewers will ask about them:

1. Fixed input duration: waveforms are center-cropped / zero-padded to
   ``duration`` seconds *before* the transform, so every sample yields a
   feature map of identical shape.
2. Front-end choice: MFCC vs. LFCC vs. log-mel is a config switch
   (``kind``), enabling the front-end ablation (LFCC is the standard
   anti-spoofing front-end in the ASVspoof literature).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torchaudio


class FeatureExtractor(nn.Module):
    """Waveform [B, 1, N] (or [1, N]) -> feature image [B, 1, F, T].

    Parameters
    ----------
    kind: one of ``mfcc``, ``lfcc``, ``logmel``.
    sample_rate: expected sample rate of the input waveform.
    n_coeffs: number of MFCC/LFCC coefficients or mel bands.
    n_fft, hop_length: STFT parameters (dissertation: hop 512).
    duration: fixed clip length in seconds (crop/pad applied when > 0).
    normalize: per-sample standardization of the feature image.
    """

    KINDS = ("mfcc", "lfcc", "logmel")

    def __init__(
        self,
        kind: str = "mfcc",
        sample_rate: int = 16000,
        n_coeffs: int = 40,
        n_fft: int = 1024,
        hop_length: int = 512,
        duration: float = 4.0,
        normalize: bool = True,
    ) -> None:
        super().__init__()
        if kind not in self.KINDS:
            raise ValueError(f"kind must be one of {self.KINDS}, got {kind!r}")
        self.kind = kind
        self.sample_rate = sample_rate
        self.duration = duration
        self.normalize = normalize
        self.num_samples = int(round(duration * sample_rate)) if duration > 0 else 0

        if kind == "mfcc":
            self.transform = torchaudio.transforms.MFCC(
                sample_rate=sample_rate,
                n_mfcc=n_coeffs,
                melkwargs={
                    "n_fft": n_fft,
                    "hop_length": hop_length,
                    "n_mels": max(n_coeffs, 64),
                },
            )
        elif kind == "lfcc":
            self.transform = torchaudio.transforms.LFCC(
                sample_rate=sample_rate,
                n_lfcc=n_coeffs,
                speckwargs={"n_fft": n_fft, "hop_length": hop_length},
            )
        else:  # logmel
            self.transform = nn.Sequential(
                torchaudio.transforms.MelSpectrogram(
                    sample_rate=sample_rate,
                    n_fft=n_fft,
                    hop_length=hop_length,
                    n_mels=n_coeffs,
                ),
                torchaudio.transforms.AmplitudeToDB(stype="power"),
            )

    def fix_length(self, waveform: torch.Tensor) -> torch.Tensor:
        """Center-crop or right-pad the last dim to ``self.num_samples``."""
        if self.num_samples <= 0:
            return waveform
        n = waveform.shape[-1]
        if n > self.num_samples:
            start = (n - self.num_samples) // 2
            waveform = waveform[..., start : start + self.num_samples]
        elif n < self.num_samples:
            pad = self.num_samples - n
            waveform = torch.nn.functional.pad(waveform, (0, pad))
        return waveform

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        if waveform.dim() == 2:  # [1, N] -> [B=1, 1, N]
            waveform = waveform.unsqueeze(0)
        if waveform.dim() != 3 or waveform.shape[1] != 1:
            raise ValueError(f"expected [B, 1, N] waveform, got {tuple(waveform.shape)}")
        waveform = self.fix_length(waveform)
        feats = self.transform(waveform)  # [B, 1, F, T]
        if self.normalize:
            mean = feats.mean(dim=(-2, -1), keepdim=True)
            std = feats.std(dim=(-2, -1), keepdim=True).clamp_min(1e-6)
            feats = (feats - mean) / std
        return feats


def load_audio(path: str, target_sr: int = 16000) -> torch.Tensor:
    """Load an audio file (wav/flac) as mono float32 [1, N] at ``target_sr``.

    Uses soundfile (robust across torchaudio backend changes) and
    torchaudio.functional.resample for rate conversion.
    """
    import soundfile as sf

    data, sr = sf.read(path, dtype="float32", always_2d=True)  # [N, C]
    wav = torch.from_numpy(data.T)  # [C, N]
    if wav.shape[0] > 1:
        wav = wav.mean(dim=0, keepdim=True)
    if sr != target_sr:
        wav = torchaudio.functional.resample(wav, sr, target_sr)
    return wav
