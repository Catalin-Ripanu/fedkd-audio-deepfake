import pandas as pd
import pytest
import torch

from fedkd_add.data import AudioSpoofDataset, read_manifest


def test_read_manifest_split_filter(manifest_csv):
    df_all = read_manifest(str(manifest_csv))
    df_train = read_manifest(str(manifest_csv), split="train")
    assert len(df_all) == 8 and len(df_train) == 6
    assert set(df_train["split"]) == {"train"}


def test_read_manifest_validates_columns(tmp_path):
    bad = tmp_path / "bad.csv"
    pd.DataFrame({"path": ["x"], "label": [0]}).to_csv(bad, index=False)
    with pytest.raises(ValueError, match="missing columns"):
        read_manifest(str(bad))


def test_read_manifest_empty_split(manifest_csv):
    with pytest.raises(ValueError, match="no rows"):
        read_manifest(str(manifest_csv), split="dev")


def test_audio_dataset_getitem(manifest_df, small_fe):
    ds = AudioSpoofDataset(manifest_df, small_fe)
    assert len(ds) == 8
    feats, label = ds[0]
    assert feats.dim() == 3 and feats.shape[0] == 1
    assert feats.shape[1] == 13
    assert label == 0
    _, label1 = ds[1]
    assert label1 == 1
    assert torch.equal(
        ds.labels, torch.tensor([0, 1, 0, 1, 0, 1, 0, 1])
    )


def test_audio_dataset_batches_uniform_shape(manifest_df, small_fe):
    from torch.utils.data import DataLoader

    ds = AudioSpoofDataset(manifest_df, small_fe)
    x, y = next(iter(DataLoader(ds, batch_size=4)))
    assert x.shape[0] == 4 and y.shape == (4,)
