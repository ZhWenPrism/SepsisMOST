import pickle

import numpy as np

from sepsis_most.training import Standardiser
from sepsis_most.training.data import Standardiser as LegacyStandardiser


def test_standardiser_keeps_public_imports_arrays_and_pickle_compatibility():
    assert Standardiser is LegacyStandardiser
    X = np.arange(24, dtype=np.float32).reshape(3, 2, 4)
    S = np.array([[1., 3.], [2., 5.], [1000., 2000.]], dtype=np.float32)
    fitted = Standardiser.fit(X, S, np.array([0, 1]), n_raw=1)
    restored = pickle.loads(pickle.dumps(fitted))
    expected = fitted.transform(X, S)
    for actual, original in zip(restored.transform(X, S), expected):
        np.testing.assert_array_equal(actual, original)
    np.testing.assert_array_equal(fitted.mu[:1], [0])
    np.testing.assert_array_equal(fitted.sd[:1], [1])
    np.testing.assert_array_equal(fitted.smu, [1.5, 4.])
    missing = S.copy()
    missing[2, 0] = np.nan
    Xn, Sn = restored.transform_for_scoring(X, missing)
    assert Xn.dtype == Sn.dtype == np.float32
    assert Sn[2, 0] == 0


def test_standardiser_pickles_using_the_old_data_module_still_load():
    fitted = Standardiser(np.zeros(2), np.ones(2), np.zeros(1), np.ones(1))
    original_module = Standardiser.__module__
    try:
        Standardiser.__module__ = "sepsis_most.training.data"
        payload = pickle.dumps(fitted)
    finally:
        Standardiser.__module__ = original_module
    restored = pickle.loads(payload)
    np.testing.assert_array_equal(restored.mu, fitted.mu)
    np.testing.assert_array_equal(restored.ssd, fitted.ssd)
