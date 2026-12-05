
from pathlib import Path

import numpy as np
import pytest

from sepsis_most.graph import SOFAEGraph, build_sofae_graph


@pytest.mark.parametrize("existing", [True, False])
def test_failed_graph_serialisation_preserves_the_destination_and_cleans_partial_files(tmp_path, monkeypatch, onsets, existing):
    graph = build_sofae_graph(onsets, min_support=5)
    target = tmp_path / "graph.npz"
    if existing:
        graph.save(target)
    before = target.read_bytes() if existing else None

    def fail(file, **arrays):
        if hasattr(file, "write"):
            file.write(b"partial archive")
        else:
            Path(file).write_bytes(b"partial archive")
        raise OSError("synthetic archive failure")

    monkeypatch.setattr(np, "savez_compressed", fail)
    with pytest.raises(OSError, match="synthetic archive failure"):
        graph.save(target)
    assert (target.read_bytes() if target.exists() else None) == before
    assert sorted(p.name for p in tmp_path.iterdir()) == (["graph.npz"] if existing else [])


def test_save_and_load_use_the_exact_requested_path_without_an_implicit_suffix(tmp_path, onsets):
    graph = build_sofae_graph(onsets, min_support=5)
    target = tmp_path / "frozen-graph"
    graph.save(target)
    assert target.is_file() and not target.with_suffix(".npz").exists()
    restored = SOFAEGraph.load(target)
    np.testing.assert_array_equal(restored.embeddings, graph.embeddings)
