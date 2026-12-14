import os
from pathlib import Path

import numpy as np
import pytest

from test_training_metadata_write_failure import command


@pytest.mark.parametrize("previous", [False, True])
@pytest.mark.parametrize("failure", ["checkpoint", "split", "summary"])
def test_training_output_failure_restores_the_entire_run(tmp_path, monkeypatch, previous, failure):
    target = tmp_path / "model.pt"
    destinations = [target, target.with_suffix(".split.npz"), target.with_suffix(".summary.json")]
    original = {path: ("old " + path.name).encode() for path in destinations}
    if previous:
        for path, content in original.items():
            path.write_bytes(content)
    module = command(monkeypatch, target)
    broken = target if failure == "checkpoint" else target.with_suffix("." + failure + (".npz" if failure == "split" else ".json"))
    replace = os.replace
    failed = False

    def fail_once(source, destination, *args, **kwargs):
        nonlocal failed
        if Path(destination) == broken and not failed:
            failed = True
            raise OSError("publication failed")
        return replace(source, destination, *args, **kwargs)

    monkeypatch.setattr(os, "replace", fail_once)
    with pytest.raises(OSError, match="publication failed"):
        module.main()
    assert failed
    if previous:
        assert {path: path.read_bytes() for path in destinations} == original
    else:
        assert not any(path.exists() for path in destinations)
    assert sorted(path.name for path in tmp_path.iterdir()) == (
        sorted(path.name for path in destinations) if previous else [])


def test_checkpoint_serialization_failure_does_not_touch_metadata(tmp_path, monkeypatch):
    target = tmp_path / "model.pt"
    paths = [target, target.with_suffix(".split.npz"), target.with_suffix(".summary.json")]
    for path in paths:
        path.write_bytes(b"previous")
    module = command(monkeypatch, target)

    def fail(path):
        Path(path).write_bytes(b"partial checkpoint")
        raise OSError("checkpoint serialization failed")

    monkeypatch.setattr(module, "SepsisMOSTEnsemble", lambda *args: type("Ensemble", (), {"save": staticmethod(fail)})())
    with pytest.raises(OSError, match="checkpoint serialization failed"):
        module.main()
    assert all(path.read_bytes() == b"previous" for path in paths)
    assert len(list(tmp_path.iterdir())) == 3


def test_failed_recovery_retains_backups(tmp_path, monkeypatch):
    target = tmp_path / "model.pt"
    paths = [target, target.with_suffix(".split.npz"), target.with_suffix(".summary.json")]
    for path in paths:
        path.write_bytes(b"previous")
    module = command(monkeypatch, target)
    replace = os.replace

    def fail(source, destination, *args, **kwargs):
        if Path(destination) == paths[2] or (Path(source).name == "backup-0" and Path(destination) == target):
            raise OSError("disk error")
        return replace(source, destination, *args, **kwargs)

    monkeypatch.setattr(os, "replace", fail)
    with pytest.raises(RuntimeError, match="recovery copies retained"):
        module.main()
    stages = list(tmp_path.glob(".training-*"))
    assert len(stages) == 1
    assert (stages[0] / "backup-0").read_bytes() == b"previous"
    assert paths[1].read_bytes() == paths[2].read_bytes() == b"previous"
