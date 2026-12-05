
import sys

import numpy as np
import pandas as pd
import pytest

from sepsis_most.graph import SOFAEGraph


def run_cli(tmp_path, monkeypatch, graph_cli, values):
    source, target = tmp_path / "onsets.csv", tmp_path / "graph.npz"
    frame = pd.DataFrame({c: values for c in graph_cli.INPUT_COLUMNS})
    frame.to_csv(source, index=False)
    monkeypatch.setattr(sys, "argv", ["build_sofae_graph", "--onsets", str(source), "--out", str(target),
                                     "--datetime", "--min-support", "1"])
    graph_cli.main()
    return target


def test_malformed_datetimes_cannot_become_missing_events(tmp_path, monkeypatch, graph_cli):
    with pytest.raises(ValueError, match="invalid datetime onset column"):
        run_cli(tmp_path, monkeypatch, graph_cli, ["2020-01-01", "not-a-time"])
    assert not (tmp_path / "graph.npz").exists()


def test_mixed_valid_date_formats_retain_all_events(tmp_path, monkeypatch, graph_cli):
    target = run_cli(tmp_path, monkeypatch, graph_cli,
                     ["2020-01-01", "2020-01-02T00:00:00", "2020-01-03 00:00:00"])
    assert SOFAEGraph.load(target).relations.counts.tolist() == [3]*9


def test_empty_datetime_cells_remain_missing(tmp_path, monkeypatch, graph_cli):
    target = run_cli(tmp_path, monkeypatch, graph_cli, ["2020-01-01", "", np.nan])
    assert SOFAEGraph.load(target).relations.counts.tolist() == [1]*9
