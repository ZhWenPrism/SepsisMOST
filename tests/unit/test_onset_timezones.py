
import numpy as np
import pandas as pd
import pytest

from sepsis_most.constants import ORGANS
from sepsis_most.graph import build_sofae_graph
from sepsis_most.graph.relations import add_mods_onset


@pytest.mark.parametrize("zone", ["UTC", "Etc/GMT-8", "Etc/GMT+5"])
def test_timezone_aware_graphs_match_numeric_hour_relations(onsets, zone):
    base = pd.Timestamp("2020-01-01", tz=zone)
    timed = onsets.apply(lambda c: base + pd.to_timedelta(c, unit="h"))
    original = timed.copy(deep=True)
    numeric = build_sofae_graph(onsets, min_support=5)
    graph = build_sofae_graph(timed, min_support=5)
    for name in ["precedence", "cooccurrence", "trigger", "counts"]:
        np.testing.assert_array_equal(getattr(graph.relations, name), getattr(numeric.relations, name))
    assert isinstance(add_mods_onset(timed)["mods"].dtype, pd.DatetimeTZDtype)
    pd.testing.assert_frame_equal(timed, original)


def test_all_missing_naive_columns_do_not_invalidate_aware_event_times(onsets):
    base = pd.Timestamp("2020-01-01", tz="UTC")
    table = onsets.apply(lambda c: base + pd.to_timedelta(c, unit="h"))
    table["liver"] = pd.Series(pd.NaT, index=table.index, dtype="datetime64[ns]")
    table["respiratory"] = table["respiratory"].dt.tz_convert("Etc/GMT-8")
    graph = build_sofae_graph(table, min_support=5)
    assert graph.relations.counts[ORGANS.index("liver")] == 0


def test_non_missing_naive_and_aware_onsets_fail_with_an_input_error(onsets):
    base = pd.Timestamp("2020-01-01", tz="UTC")
    table = onsets.apply(lambda c: base + pd.to_timedelta(c, unit="h"))
    table["kidney"] = table["kidney"].dt.tz_localize(None)
    with pytest.raises(ValueError, match="timezone awareness"):
        build_sofae_graph(table, min_support=5)
