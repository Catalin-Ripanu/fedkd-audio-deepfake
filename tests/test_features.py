import pytest
import torch

from fedkd_add.data import FeatureExtractor, load_audio

SR = 16000


@pytest.mark.parametrize("kind", ["mfcc", "lfcc", "logmel"])
def test_feature_shapes_and_finiteness(kind):
    fe = FeatureExtractor(kind=kind, sample_rate=SR, n_coeffs=20, n_fft=512,
                          hop_length=256, duration=1.0)
    wav = torch.randn(3, 1, SR)  # exactly 1s
    feats = fe(wav)
    assert feats.shape[0] == 3 and feats.shape[1] == 1
    assert feats.shape[2] == 20  # coefficient axis
    assert torch.isfinite(feats).all()


def test_crop_and_pad_yield_same_shape():
    fe = FeatureExtractor(duration=1.0, sample_rate=SR, n_coeffs=13,
                          n_fft=512, hop_length=256)
    short = fe(torch.randn(1, 1, SR // 2))
    long = fe(torch.randn(1, 1, 3 * SR))
    exact = fe(torch.randn(1, 1, SR))
    assert short.shape == long.shape == exact.shape


def test_normalization_is_per_sample():
    fe = FeatureExtractor(duration=1.0, n_coeffs=13, n_fft=512, hop_length=256)
    feats = fe(torch.randn(4, 1, SR) * 10 + 5)
    means = feats.mean(dim=(-2, -1))
    stds = feats.std(dim=(-2, -1))
    assert torch.allclose(means, torch.zeros_like(means), atol=1e-3)
    assert torch.allclose(stds, torch.ones_like(stds), atol=1e-2)


def test_rejects_bad_kind_and_bad_shape():
    with pytest.raises(ValueError):
        FeatureExtractor(kind="cqt")
    fe = FeatureExtractor(duration=0.5)
    with pytest.raises(ValueError):
        fe(torch.randn(2, 3, SR))  # 3 channels


def test_load_audio_mono_and_resample(audio_dir):
    wav = load_audio(str(audio_dir / "utt0.wav"), target_sr=8000)
    assert wav.shape[0] == 1
    assert abs(wav.shape[1] - 4000) <= 4  # 0.5s at 8kHz
    assert wav.dtype == torch.float32
