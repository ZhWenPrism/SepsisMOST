
import numpy as np
import pytest

from sepsis_most.graph import SOFAEGraph, build_sofae_graph


@pytest.mark.parametrize("field,value", [
    ("R_prec", np.nan), ("R_co", -1.), ("R_tr", 1.1),
    ("S_prec", -1.), ("S_co", .5), ("S_tr", np.inf),
    ("counts", -1.), ("counts", .5), ("embeddings", np.nan),
    ("embeddings", np.inf), ("embeddings", 1e100),
    ("singular_values", np.nan), ("singular_values", -1.),
])
def test_invalid_numeric_archive_fields_fail_before_entering_the_model(tmp_path, onsets, field, value):
    path = tmp_path / "graph.npz"
    build_sofae_graph(onsets, min_support=5).save(path)
    with np.load(path, allow_pickle=False) as archive:
        arrays = dict(archive)
    arrays[field] = arrays[field].astype(float)
    arrays[field].flat[0] = value
    np.savez(path, **arrays)
    with pytest.raises(ValueError, match="graph archive"):
        SOFAEGraph.load(path)


@pytest.mark.parametrize("value", [np.array(-1), np.array(1.5), np.array(True), np.array([5])])
def test_pruning_metadata_does_not_silently_truncate_or_change_type(tmp_path, onsets, value):
    path = tmp_path / "graph.npz"
    build_sofae_graph(onsets, min_support=5).save(path)
    with np.load(path, allow_pickle=False) as archive:
        arrays = dict(archive)
    arrays["min_support"] = value
    np.savez(path, **arrays)
    with pytest.raises(ValueError, match="min_support"):
        SOFAEGraph.load(path)


def test_current_graph_archives_keep_their_numbers_and_metadata(tmp_path, onsets):
    path = tmp_path / "graph.npz"
    original = build_sofae_graph(onsets, min_support=5)
    original.save(path)
    restored = SOFAEGraph.load(path)
    assert restored.min_support == 5
    np.testing.assert_array_equal(restored.relations.support_precedence, original.relations.support_precedence)
    np.testing.assert_array_equal(restored.singular_values, original.singular_values)
