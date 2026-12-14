import numpy as np
import pytest

from sepsis_most.training import Standardiser


@pytest.mark.parametrize("value", [1., -1., np.nan, np.inf, -np.inf])
def test_scoring_sanitises_after_float32_conversion(value):
    st = Standardiser(np.zeros(1), np.array([1e-100]), np.zeros(1), np.array([1e-100]))
    x, s = np.full((2, 3, 1), value), np.full((2, 1), value)
    x0, s0 = x.copy(), s.copy()
    xn, sn = st.transform_for_scoring(x, s)
    assert xn.dtype == sn.dtype == np.float32
    assert np.isfinite(xn).all() and np.isfinite(sn).all()
    np.testing.assert_array_equal(xn, 0)
    np.testing.assert_array_equal(sn, 0)
    np.testing.assert_array_equal(x, x0)
    np.testing.assert_array_equal(s, s0)


def test_representable_scoring_values_retain_their_z_scores():
    st = Standardiser(np.array([1.]), np.array([2.]), np.array([3.]), np.array([4.]))
    xn, sn = st.transform_for_scoring(np.array([[[5.]]]), np.array([[11.]]))
    np.testing.assert_array_equal(xn, [[[2.]]])
    np.testing.assert_array_equal(sn, [[2.]])
