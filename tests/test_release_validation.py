import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_itw_rejects_unknown_source_label(tmp_path, monkeypatch):
    (tmp_path / "meta.csv").write_text("file,speaker,label\n0.wav,s0,unknown\n")
    (tmp_path / "0.wav").write_bytes(b"")
    monkeypatch.setattr(sys, "argv", ["prepare_itw.py", "--root", str(tmp_path), "--out", str(tmp_path / "out.csv")])
    with pytest.raises(ValueError, match="Unexpected label"):
        load_script("prepare_itw").main()


def test_asvspoof_rejects_unknown_protocol_key(tmp_path, monkeypatch):
    protocol = tmp_path / "ASVspoof2019_LA_cm_protocols" / "ASVspoof2019.LA.cm.train.trn.txt"
    protocol.parent.mkdir(parents=True)
    protocol.write_text("SPEAKER UTT - A01 unknown\n")
    audio = tmp_path / "ASVspoof2019_LA_train" / "flac" / "UTT.flac"
    audio.parent.mkdir(parents=True)
    audio.write_bytes(b"")
    monkeypatch.setattr(sys, "argv", ["prepare_asvspoof.py", "--root", str(tmp_path), "--out", str(tmp_path / "out.csv")])
    with pytest.raises(ValueError, match="Unexpected key"):
        load_script("prepare_asvspoof").main()


def test_federated_rejects_unknown_mode_and_strategy(monkeypatch):
    module = load_script("run_federated")
    cfg = SimpleNamespace(fed=SimpleNamespace(mode="unknown", strategy="fedavg"))
    monkeypatch.setattr(module, "load_config", lambda: cfg)
    with pytest.raises(ValueError, match="Unknown fed.mode"):
        module.main()
    cfg.fed.mode = "fl"
    cfg.fed.strategy = "unknown"
    with pytest.raises(ValueError, match="Unknown fed.strategy"):
        module.main()


def test_fedconfig_rejects_unknown_mode_and_strategy():
    from fedkd_add.federated import FedConfig

    with pytest.raises(ValueError, match="Unknown mode"):
        FedConfig(mode="unknown")
    with pytest.raises(ValueError, match="Unknown strategy"):
        FedConfig(strategy="unknown")
