from collections import Counter
from pathlib import Path

import numpy as np

from conftest import synthetic_cohort
from sepsis_most.training.data import load_cohort


def test_compressed_cohort_arrays_are_read_once_and_retain_values(tmp_path, monkeypatch):
    temporal, static = synthetic_cohort(n=4)
    tp, sp = tmp_path / "temporal.npz", tmp_path / "static.npz"
    np.savez_compressed(tp, **temporal)
    np.savez_compressed(sp, **static)
    reads = Counter()
    original = np.lib.npyio.NpzFile.__getitem__

    def track(archive, key):
        reads[(Path(archive.zip.filename).name, key)] += 1
        return original(archive, key)

    monkeypatch.setattr(np.lib.npyio.NpzFile, "__getitem__", track)
    cohort = load_cohort(tp, sp)
    expected = {(tp.name, key) for key in temporal} | {(sp.name, key) for key in static}
    assert set(reads) == expected
    assert all(count == 1 for count in reads.values()), reads
    for key in ("X", "atrisk", "cause", "ebin", "evt", "etime", "bin_edges"):
        np.testing.assert_array_equal(getattr(cohort, key), temporal[key])
    np.testing.assert_array_equal(cohort.S, static["S"])
    np.testing.assert_array_equal(cohort.events,
                                 np.column_stack([temporal[key] for key in ("death_h", "shock_h", "mods_h")]))
