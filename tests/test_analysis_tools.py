"""Tests for the analysis/figure tooling (paired bootstrap is load-bearing:
it makes statistical claims in the paper, so its math is tested exactly;
plot scripts get synthetic-input smoke tests)."""

import json
import re
import sys
from pathlib import Path

import numpy as np
import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

from compare_scores import (  # noqa: E402
    _cluster_index_sets,
    _draw_cluster_resample_indices,
    paired_bootstrap,
)


def _labels_scores(n=600, seed=0):
    rng = np.random.default_rng(seed)
    labels = rng.integers(0, 2, n)
    good = np.clip(0.7 * labels + rng.random(n) * 0.5, 0, 1)   # separable-ish
    bad = rng.random(n)                                        # chance
    return labels, good, bad


def test_paired_bootstrap_detects_clear_difference():
    labels, good, bad = _labels_scores()
    r = paired_bootstrap(good, bad, labels, metric="eer", n_boot=300, seed=1)
    assert r["delta"] < 0                    # good has lower EER
    assert r["ci95"][1] < 0                  # CI entirely below zero
    assert r["p_boot"] <= 0.05


def test_paired_bootstrap_null_is_exact_zero():
    labels, good, _ = _labels_scores()
    r = paired_bootstrap(good, good.copy(), labels, n_boot=100, seed=2)
    assert r["delta"] == 0.0
    assert r["ci95"] == [0.0, 0.0]


def test_bootstrap_zero_tail_is_reported_as_bound():
    labels = np.array([0, 1])
    result = paired_bootstrap(labels, 1 - labels, labels, n_boot=20, seed=0)
    assert result["p_boot_is_bound"] is True
    assert result["p_boot"] == pytest.approx(0.1)


def test_bootstrap_single_replicate_p_value_is_capped():
    labels = np.array([0, 1])
    result = paired_bootstrap(labels, 1 - labels, labels, n_boot=1, seed=0)
    assert result["p_boot"] == 1.0
    assert result["p_boot_is_bound"] is True


def test_cluster_draw_replicates_whole_speakers():
    groups = np.array(["a", "a", "b", "b", "b", "c"])
    clusters = _cluster_index_sets(groups)
    idx = _draw_cluster_resample_indices(clusters, np.random.default_rng(4))
    counts = np.bincount(idx, minlength=len(groups))
    for cluster in clusters:
        assert len(set(counts[cluster])) == 1


def test_speaker_bootstrap_is_paired_deterministic_and_exact_null():
    labels, good, bad = _labels_scores(n=300)
    groups = np.repeat(np.arange(30), 10)
    first = paired_bootstrap(
        good, bad, labels, groups=groups, n_boot=100, seed=7,
    )
    second = paired_bootstrap(
        good, bad, labels, groups=groups, n_boot=100, seed=7,
    )
    null = paired_bootstrap(
        good, good.copy(), labels, groups=groups, n_boot=100, seed=7,
    )
    assert first == second
    assert first["bootstrap_unit"] == "speaker"
    assert first["n_clusters"] == 30
    assert null["delta"] == 0.0
    assert null["ci95"] == [0.0, 0.0]


def test_speaker_bootstrap_retries_one_class_draws():
    labels = np.array([0, 0, 1, 1])
    scores_a = np.array([0.1, 0.2, 0.8, 0.9])
    scores_b = np.array([0.2, 0.3, 0.7, 0.8])
    groups = np.array(["real", "real", "spoof", "spoof"])
    result = paired_bootstrap(
        scores_a, scores_b, labels, groups=groups, n_boot=20, seed=1,
    )
    assert result["n_boot"] == 20
    assert result["n_rejected"] > 0


def test_speaker_bootstrap_fails_when_valid_budget_is_impossible():
    labels = np.array([0, 0, 1, 1])
    scores = np.array([0.1, 0.2, 0.8, 0.9])
    groups = np.array(["real", "real", "spoof", "spoof"])
    with pytest.raises(RuntimeError, match="could not obtain"):
        paired_bootstrap(
            scores, scores, labels, groups=groups, n_boot=2, max_attempts=1,
        )


def test_paired_bootstrap_rejects_mismatched_trials():
    labels, good, bad = _labels_scores()
    with pytest.raises(ValueError):
        paired_bootstrap(good[:-1], bad, labels)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"metric": "accuracy"}, "metric"),
        ({"n_boot": 0}, "n_boot"),
        ({"groups": np.array(["only"] * 600)}, "at least two"),
        ({"groups": np.array(["a"] * 599 + [""])}, "blank"),
    ],
)
def test_paired_bootstrap_rejects_invalid_inputs(kwargs, message):
    labels, good, bad = _labels_scores()
    with pytest.raises(ValueError, match=message):
        paired_bootstrap(good, bad, labels, **kwargs)


@pytest.fixture()
def synth_results(tmp_path, monkeypatch):
    """Two fake experiments x 2 seeds with JSON metrics + score npz, wired so
    the scripts' REPO_ROOT points at tmp_path."""
    rng = np.random.default_rng(0)
    labels = rng.integers(0, 2, 400)
    manifest_dir = tmp_path / "data" / "manifests"
    manifest_dir.mkdir(parents=True)
    speakers = np.repeat([f"speaker-{index}" for index in range(40)], 10)
    manifest = ["path,label,speaker,attack,split"]
    manifest.extend(
        f"audio/{index}.wav,{label},{speaker},-,eval"
        for index, (label, speaker) in enumerate(zip(labels, speakers))
    )
    (manifest_dir / "in_the_wild.csv").write_text("\n".join(manifest) + "\n")
    for exp, quality in (("centralized_mfcc", 0.2), ("flkd_r18", 0.6)):
        d = tmp_path / "results" / exp
        d.mkdir(parents=True)
        for seed in (42, 43):
            tag = f"resnet18_seed{seed}" if "centralized" in exp else \
                  f"resnet18_fl_kd_by_attack_seed{seed}"
            metrics = {}
            for split in ("in_domain", "out_domain"):
                s = np.clip(quality * labels + rng.random(400) * (1 - quality / 2), 0, 1)
                np.savez_compressed(d / f"{tag}_scores_{split}.npz",
                                    scores=s, labels=labels)
                metrics[split] = {"eer": 0.5 - quality / 3 + seed * 1e-3,
                                  "auroc": 0.5 + quality / 3}
            (d / f"{tag}.json").write_text(json.dumps({"metrics": metrics}))
    for mod in ("plot_score_distributions", "plot_det", "plot_summary_forest",
                "compare_scores"):
        monkeypatch.setattr(sys.modules.get(mod) or __import__(mod),
                            "REPO_ROOT", tmp_path, raising=True)
    return tmp_path


def test_plot_score_distributions_smoke(synth_results):
    import plot_score_distributions as psd

    out = "figs/dist.pdf"
    psd.main([
        "Base=centralized_mfcc/resnet18_seed*",
        "FedKD=flkd_r18/resnet18_fl_kd_by_attack_seed*",
        "--out", out, "--bins", "10",
    ])
    assert (synth_results / out).exists()


def test_plot_det_smoke(synth_results):
    import plot_det as pd_

    out = "figs/det.pdf"
    pd_.main([
        "Base=centralized_mfcc/resnet18_seed*=centralized",
        "FedKD=flkd_r18/resnet18_fl_kd_by_attack_seed*=fedkd",
        "--split", "out_domain", "--out", out,
    ])
    assert (synth_results / out).exists()


def test_plot_summary_forest_smoke(synth_results):
    import plot_summary_forest as psf

    out = "figs/forest.pdf"
    psf.main([
        str(synth_results / "results/centralized_mfcc"),
        str(synth_results / "results/flkd_r18"),
        "--out", out,
    ])
    assert (synth_results / out).exists()


def test_compare_scores_cli_matches_seeds(synth_results, capsys):
    import compare_scores as cs

    cs.main([
        "--a", "results/centralized_mfcc/resnet18",
        "--b", "results/flkd_r18/resnet18_fl_kd_by_attack",
        "--split", "out_domain", "--n-boot", "50",
    ])
    out = capsys.readouterr().out
    assert "seed 42" in out and "seed 43" in out
    assert "across seeds" in out and "LaTeX" in out


def test_compare_scores_cli_speaker_manifest_alignment(synth_results, capsys):
    import compare_scores as cs

    cs.main([
        "--a", "results/centralized_mfcc/resnet18",
        "--b", "results/flkd_r18/resnet18_fl_kd_by_attack",
        "--split", "out_domain", "--n-boot", "20",
        "--bootstrap-unit", "speaker",
        "--manifest", "data/manifests/in_the_wild.csv",
    ])
    out = capsys.readouterr().out
    assert "paired speaker bootstrap" in out
    assert "manifest: data/manifests/in_the_wild.csv" in out
    assert str(synth_results) not in out
    assert "sha256=" in out and "speakers=40" in out
    assert "valid=20" in out


def test_compare_scores_cli_rejects_manifest_label_mismatch(synth_results):
    import compare_scores as cs

    manifest = synth_results / "data" / "manifests" / "in_the_wild.csv"
    text = manifest.read_text()
    first_label = text.splitlines()[1].split(",")[1]
    replacement = "1" if first_label == "0" else "0"
    manifest.write_text(text.replace(f",{first_label},speaker-0,", f",{replacement},speaker-0,", 1))
    with pytest.raises(SystemExit, match="manifest labels do not match"):
        cs.main([
            "--a", "results/centralized_mfcc/resnet18",
            "--b", "results/flkd_r18/resnet18_fl_kd_by_attack",
            "--split", "out_domain", "--n-boot", "10",
            "--bootstrap-unit", "speaker",
            "--manifest", "data/manifests/in_the_wild.csv",
        ])


def test_family_colors_are_valid_and_stable():
    from fig_style import CLASS_COLORS, FAMILY_COLORS, family_of

    hexre = re.compile(r"^#[0-9A-Fa-f]{6}$")
    vals = list(FAMILY_COLORS.values()) + list(CLASS_COLORS.values())
    assert all(hexre.match(v) for v in vals)
    assert len(set(FAMILY_COLORS.values())) == len(FAMILY_COLORS)
    assert family_of("centralized_logmel") == "centralized"
    assert family_of("kd_vit_to_r50") == "kd"
    assert family_of("mtkd_entropy") == "kd"
    assert family_of("fl_prox_mu0.001") == "fl"
    assert family_of("flkd_r18_logmel") == "fedkd"
    assert family_of("dp_clip10_sigma0.01") == "dp"
