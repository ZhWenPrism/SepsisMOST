
import sys

import pandas as pd
import pytest


def test_edge_serialisation_failure_keeps_the_existing_graph_and_edge_list(tmp_path, monkeypatch, graph_cli, onsets):
    source, target = tmp_path / "onsets.csv", tmp_path / "graph.npz"
    onsets.head(3).to_csv(source, index=False)
    edge_path = target.with_suffix(".edges.csv")
    target.write_bytes(b"previous graph")
    edge_path.write_text("previous edges", encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["build_sofae_graph", "--onsets", str(source), "--out", str(target)])

    def fail(*args, **kwargs):
        raise OSError("synthetic edge serialization failure")

    monkeypatch.setattr(pd.DataFrame, "to_csv", fail)
    with pytest.raises(OSError, match="synthetic edge"):
        graph_cli.main()
    assert target.read_bytes() == b"previous graph"
    assert edge_path.read_text(encoding="utf-8") == "previous edges"
    assert {p.name for p in tmp_path.iterdir()} == {"onsets.csv", "graph.npz", "graph.edges.csv"}


@pytest.mark.parametrize("collision", ["graph", "edges"])
def test_output_paths_cannot_overwrite_the_onset_source(tmp_path, monkeypatch, graph_cli, onsets, collision):
    source = tmp_path / "graph.edges.csv"
    onsets.head(3).to_csv(source, index=False)
    before = source.read_bytes()
    target = source if collision == "graph" else tmp_path / "graph.npz"
    monkeypatch.setattr(sys, "argv", ["build_sofae_graph", "--onsets", str(source), "--out", str(target)])
    with pytest.raises(ValueError, match="distinct"):
        graph_cli.main()
    assert source.read_bytes() == before
