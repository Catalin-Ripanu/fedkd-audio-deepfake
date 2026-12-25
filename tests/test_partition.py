import numpy as np
import pandas as pd
import pytest

from fedkd_add.data.partition import (
    make_partition,
    partition_by_attack,
    partition_by_group,
    partition_dirichlet,
    partition_iid,
)


def _big_df(n=400, seed=0):
    rng = np.random.default_rng(seed)
    labels = (rng.random(n) < 0.6).astype(int)
    attacks = np.where(labels == 1, rng.choice(["A01", "A02", "A03", "A04"], n), "-")
    speakers = rng.choice([f"spk{i}" for i in range(20)], n)
    return pd.DataFrame(
        dict(path="x", label=labels, speaker=speakers, attack=attacks, split="train")
    )


def _assert_valid(parts, n):
    allidx = np.concatenate(parts)
    assert len(allidx) == n
    assert len(np.unique(allidx)) == n


def test_iid_covers_and_balances():
    labels = np.arange(100) % 2
    parts = partition_iid(labels, 4, seed=1)
    _assert_valid(parts, 100)
    sizes = [len(p) for p in parts]
    assert max(sizes) - min(sizes) <= 1


def test_dirichlet_skew_increases_as_alpha_decreases():
    labels = (np.random.default_rng(0).random(2000) < 0.5).astype(int)

    def skew(alpha):
        parts = partition_dirichlet(labels, 4, alpha=alpha, seed=3)
        _assert_valid(parts, 2000)
        fracs = [labels[p].mean() for p in parts]  # spoof fraction per client
        return np.std(fracs)

    assert skew(0.1) > skew(100.0)


def test_by_group_keeps_groups_whole():
    df = _big_df()
    parts = partition_by_group(df["speaker"].values, 4, seed=0)
    _assert_valid(parts, len(df))
    assigned = {}
    for k, p in enumerate(parts):
        for s in df.loc[p, "speaker"]:
            assert assigned.setdefault(s, k) == k, "speaker split across clients"


def test_by_attack_gives_disjoint_attacks_and_bonafide_everywhere():
    df = _big_df()
    parts = partition_by_attack(df, 4, seed=0)
    _assert_valid(parts, len(df))
    seen = {}
    for k, p in enumerate(parts):
        sub = df.loc[p]
        assert (sub["label"] == 0).sum() > 0, "client lacks bona-fide data"
        for a in sub.loc[sub["label"] == 1, "attack"].unique():
            assert seen.setdefault(a, k) == k, "attack split across clients"


def test_make_partition_dispatch_and_unknown():
    df = _big_df()
    for scheme in ("iid", "dirichlet", "by_speaker", "by_attack"):
        parts = make_partition(df, scheme, 4, seed=0)
        _assert_valid(parts, len(df))
    with pytest.raises(ValueError, match="unknown partition"):
        make_partition(df, "nope", 4)
