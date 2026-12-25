"""Federated client partitioning strategies.

The dissertation only used label-Dirichlet non-IID (alpha = 0.5). For a
binary, heavily imbalanced task that is a weak heterogeneity model, so two
realistic alternatives are added:

- ``by_speaker``: each client holds disjoint speakers (natural federation:
  every organization has its own users).
- ``by_attack``: spoofed utterances are partitioned so each client sees a
  disjoint subset of attack systems (A01..A06 on ASVspoof-LA train);
  bona-fide audio is spread IID. This models organizations facing different
  spoofing threats and is the most interesting generalization stressor.

All functions return ``list[np.ndarray]`` of row indices into the manifest,
covering every index exactly once (a property enforced by unit tests).
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def _check_partition(parts: list[np.ndarray], n: int) -> list[np.ndarray]:
    allidx = np.concatenate(parts) if parts else np.array([], dtype=int)
    assert len(allidx) == n and len(np.unique(allidx)) == n, "invalid partition"
    return [np.sort(p).astype(int) for p in parts]


def partition_iid(labels: np.ndarray, n_clients: int, seed: int = 0) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(labels))
    return _check_partition(np.array_split(idx, n_clients), len(labels))


def partition_dirichlet(
    labels: np.ndarray, n_clients: int, alpha: float = 0.5, seed: int = 0,
    min_size: int = 2,
) -> list[np.ndarray]:
    """Label-Dirichlet partition (Hsu et al., 2019 style).

    For each class, sample client proportions ~ Dir(alpha) and split that
    class's indices accordingly. Retries until every client has at least
    ``min_size`` samples.
    """
    rng = np.random.default_rng(seed)
    labels = np.asarray(labels)
    n = len(labels)
    for _attempt in range(100):
        parts: list[list[int]] = [[] for _ in range(n_clients)]
        for c in np.unique(labels):
            cls_idx = np.where(labels == c)[0]
            rng.shuffle(cls_idx)
            props = rng.dirichlet([alpha] * n_clients)
            cuts = (np.cumsum(props)[:-1] * len(cls_idx)).astype(int)
            for client, chunk in enumerate(np.split(cls_idx, cuts)):
                parts[client].extend(chunk.tolist())
        sizes = [len(p) for p in parts]
        if min(sizes) >= min_size:
            return _check_partition([np.array(p) for p in parts], n)
    raise RuntimeError("could not build Dirichlet partition with min_size samples/client")


def partition_by_group(
    groups: np.ndarray | pd.Series, n_clients: int, seed: int = 0
) -> list[np.ndarray]:
    """Assign whole groups (e.g. speakers) to clients, greedily balancing sizes."""
    groups = pd.Series(np.asarray(groups))
    rng = np.random.default_rng(seed)
    uniq = groups.unique()
    rng.shuffle(uniq)
    counts = groups.value_counts()
    order = sorted(uniq, key=lambda g: -counts[g])  # biggest groups first
    sizes = np.zeros(n_clients)
    assign: dict = {}
    for g in order:
        client = int(np.argmin(sizes))
        assign[g] = client
        sizes[client] += counts[g]
    parts = [np.where(groups.map(assign).values == k)[0] for k in range(n_clients)]
    return _check_partition(parts, len(groups))


def partition_by_attack(
    df: pd.DataFrame, n_clients: int, seed: int = 0,
    attack_col: str = "attack", label_col: str = "label",
) -> list[np.ndarray]:
    """Disjoint attack systems per client; bona-fide spread IID.

    Each client sees all `label==0` speakers (IID split) but only its own
    subset of attack systems for `label==1`.
    """
    rng = np.random.default_rng(seed)
    spoof_mask = df[label_col].values == 1
    spoof_idx = np.where(spoof_mask)[0]
    bona_idx = np.where(~spoof_mask)[0]

    spoof_groups = partition_by_group(
        df.loc[spoof_idx, attack_col].values, n_clients, seed=seed
    )
    spoof_parts = [spoof_idx[g] for g in spoof_groups]

    rng.shuffle(bona_idx)
    bona_parts = np.array_split(bona_idx, n_clients)

    parts = [np.concatenate([s, b]) for s, b in zip(spoof_parts, bona_parts)]
    return _check_partition(parts, len(df))


PARTITIONERS = {
    "iid": lambda df, n, seed, **kw: partition_iid(df["label"].values, n, seed),
    "dirichlet": lambda df, n, seed, **kw: partition_dirichlet(
        df["label"].values, n, alpha=kw.get("alpha", 0.5), seed=seed
    ),
    "by_speaker": lambda df, n, seed, **kw: partition_by_group(
        df["speaker"].values, n, seed
    ),
    "by_attack": lambda df, n, seed, **kw: partition_by_attack(df, n, seed),
}


def make_partition(df: pd.DataFrame, scheme: str, n_clients: int, seed: int = 0, **kw):
    if scheme not in PARTITIONERS:
        raise ValueError(f"unknown partition scheme {scheme!r}; options: {list(PARTITIONERS)}")
    return PARTITIONERS[scheme](df, n_clients, seed, **kw)
