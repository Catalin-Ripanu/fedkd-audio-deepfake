import pytest
import torch

from fedkd_add.models import count_parameters, create_model


@pytest.mark.parametrize("name", ["resnet18", "resnet50"])
def test_resnets_forward_from_feature_geometry(name):
    model = create_model(name, pretrained=False, in_channels=1, input_size=64)
    x = torch.randn(2, 1, 40, 126)  # MFCC-like geometry, resized internally
    out = model(x)
    assert out.shape == (2, 2)
    assert torch.isfinite(out).all()


def test_vit_forward_resizes_to_224():
    model = create_model("vit_b_16", pretrained=False, in_channels=1)
    assert model.input_size == 224
    out = model(torch.randn(1, 1, 40, 126))
    assert out.shape == (1, 2)


def test_param_counts_match_paper_scale():
    r18 = count_parameters(create_model("resnet18", pretrained=False))
    r50 = count_parameters(create_model("resnet50", pretrained=False))
    vit = count_parameters(create_model("vit_b_16", pretrained=False))
    assert 10e6 < r18 < 13e6      # ~11.2M in the dissertation
    assert 23e6 < r50 < 27e6      # ~25.6M
    assert 80e6 < vit < 90e6      # ~86.7M
    assert r18 < r50 < vit


def test_unknown_model_raises():
    with pytest.raises(ValueError, match="unknown model"):
        create_model("alexnet")


def test_gradients_flow_through_adapted_stem():
    model = create_model("resnet18", pretrained=False, in_channels=1, input_size=64)
    x = torch.randn(2, 1, 40, 126)
    loss = model(x).sum()
    loss.backward()
    stem = model.backbone.conv1.weight
    assert stem.grad is not None and torch.isfinite(stem.grad).all()
