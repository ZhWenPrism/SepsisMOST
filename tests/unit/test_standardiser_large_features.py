import numpy as np
import pytest

from sepsis_most.training import Standardiser


@pytest.mark.parametrize("large", [1e20, 1e30])
def test_float32_training_moments_do_not_overflow(large):
    x = np.array([large, -large, large / 2, -large / 2], np.float32).reshape(4, 1, 1)
    s = x[:, 0].copy()
    x0, s0 = x.copy(), s.copy()
    st = Standardiser.fit(x, s, [0, 1], n_raw=0)
    xn, sn = st.transform(x, s)
    assert all(value.dtype == np.float32 for value in (st.mu, st.sd, st.smu, st.ssd, xn, sn))
    np.testing.assert_allclose(xn[:, 0, 0], [1, -1, .5, -.5], rtol=1e-6)
    np.testing.assert_allclose(sn[:, 0], [1, -1, .5, -.5], rtol=1e-6)
    np.testing.assert_array_equal(x, x0)
    np.testing.assert_array_equal(s, s0)


def test_large_raw_channels_keep_their_native_scale():
    x = np.array([1e20, -1e20], np.float32).reshape(2, 1, 1)
    st = Standardiser.fit(x, np.ones((2, 1), np.float32), [0, 1], n_raw=1)
    np.testing.assert_array_equal(st.mu, [0])
    np.testing.assert_array_equal(st.sd, [1])
