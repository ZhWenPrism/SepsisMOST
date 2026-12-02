import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from sepsis_most.training import TrainingConfig


def command(monkeypatch, target):
    source = Path(__file__).resolve().parents[2] / "scripts/train/train_sepsis_most.py"
    spec = importlib.util.spec_from_file_location("training_metadata_command_test", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    data = SimpleNamespace(X=np.zeros((4, 1, 7)), S=np.zeros((4, 2)),
                           events=np.zeros((4, 3)), bin_edges=np.array([6., 12.]))
    cfg = TrainingConfig(seeds=(42,))
    std = SimpleNamespace(transform=lambda x, s: (x, s))
    member = SimpleNamespace(cpu=lambda: None)
    monkeypatch.setattr(module.TrainingConfig, "from_yaml", lambda *a: cfg)
    monkeypatch.setattr(module, "load_cohort", lambda *a: data)
    monkeypatch.setattr(module, "stratified_split",
                        lambda *a: (np.array([0, 1]), np.array([2]), np.array([3])))
    monkeypatch.setattr(module.Standardiser, "fit", lambda *a: std)
    monkeypatch.setattr(module.SOFAEGraph, "load", lambda *a: SimpleNamespace(
        organ_embeddings=np.zeros((6, 4)), coupling=np.eye(6)))
    monkeypatch.setattr(module, "train_network", lambda *a, **k: (member, .7, [.7]))
    monkeypatch.setattr(module, "SepsisMOSTEnsemble",
                        lambda *a: SimpleNamespace(save=lambda path: Path(path).write_bytes(b"checkpoint")))
    monkeypatch.setattr(sys, "argv", ["train", "--temporal", "synthetic.npz",
                        "--static", "static.npz", "--graph", "graph.npz", "--out", str(target)])
    return module


@pytest.mark.parametrize("serializer", ["split", "summary"])
def test_serialization_failure_preserves_existing_training_metadata(tmp_path, monkeypatch, serializer):
    target = tmp_path / "model.pt"
    split, summary = target.with_suffix(".split.npz"), target.with_suffix(".summary.json")
    split.write_bytes(b"previous split")
    summary.write_bytes(b"previous summary")
    module = command(monkeypatch, target)

    if serializer == "split":
        def fail(destination, **arrays):
            if hasattr(destination, "write"):
                destination.write(b"partial split")
            else:
                Path(destination).write_bytes(b"partial split")
            raise OSError("split serialization failed")
        monkeypatch.setattr(module.np, "savez", fail)
    else:
        def fail(*args, **kwargs):
            raise OSError("summary serialization failed")
        monkeypatch.setattr(module.json, "dumps", fail)
    with pytest.raises(OSError, match="serialization failed"):
        module.main()
    assert split.read_bytes() == b"previous split"
    assert summary.read_bytes() == b"previous summary"
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "model.pt", "model.split.npz", "model.summary.json"]


def test_successful_training_metadata_keeps_the_existing_file_contract(tmp_path, monkeypatch):
    import json
    target = tmp_path / "model.pt"
    command(monkeypatch, target).main()
    with np.load(target.with_suffix(".split.npz"), allow_pickle=False) as split:
        np.testing.assert_array_equal(split["train"], [0, 1])
        np.testing.assert_array_equal(split["val"], [2])
        np.testing.assert_array_equal(split["test"], [3])
    summary = json.loads(target.with_suffix(".summary.json").read_text(encoding="utf-8"))
    assert summary["seeds"]["42"]["val_mean_cindex"] == [.7]
    assert not list(tmp_path.glob("*.tmp"))
