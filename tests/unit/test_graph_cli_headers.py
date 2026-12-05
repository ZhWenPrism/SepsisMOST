
import sys

import pytest


@pytest.mark.parametrize("column", ["kidney", "sepsis"])
def test_duplicate_canonical_columns_fail_before_graph_outputs_are_written(tmp_path, monkeypatch, graph_cli, onsets, column):
    source, target = tmp_path / "onsets.csv", tmp_path / "graph.npz"
    frame = onsets.head(3).copy()
    frame.insert(0, column, frame[column], allow_duplicates=True)
    frame.to_csv(source, index=False)
    monkeypatch.setattr(sys, "argv", ["build_sofae_graph", "--onsets", str(source), "--out", str(target)])
    with pytest.raises(ValueError, match="duplicate onset CSV"):
        graph_cli.main()
    assert not target.exists()


def test_unique_bom_prefixed_headers_keep_normal_csv_support(tmp_path, monkeypatch, graph_cli, onsets):
    source, target = tmp_path / "onsets.csv", tmp_path / "graph.npz"
    onsets.head(3).to_csv(source, index=False, encoding="utf-8-sig")
    monkeypatch.setattr(sys, "argv", ["build_sofae_graph", "--onsets", str(source), "--out", str(target), "--min-support", "1"])
    graph_cli.main()
    assert target.is_file() and target.with_suffix(".edges.csv").is_file()
