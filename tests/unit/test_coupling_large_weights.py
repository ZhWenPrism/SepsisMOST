import numpy as np

from sepsis_most.graph.coupling.precedence import coupling_matrix


def test_large_finite_weights_keep_nonzero_normalized_coupling():
    weights = np.full((8, 8), np.finfo(np.float32).max, dtype=np.float32)
    weights[:6, 1] = 0
    original = weights.copy()
    with np.errstate(over="raise", invalid="raise"):
        result = coupling_matrix(weights)
    assert result.dtype == np.float32
    np.testing.assert_allclose(result[:, 0], 1 / 6)
    np.testing.assert_array_equal(result[:, 1], 0)
    np.testing.assert_allclose(result.sum(0), [1, 0, 1, 1, 1, 1])
    np.testing.assert_array_equal(weights, original)


def test_ordinary_and_tiny_weights_preserve_existing_float32_results():
    for scale in (1., 1e-10):
        weights = np.arange(36, dtype=np.float32).reshape(6, 6) * scale
        expected = weights / (weights.sum(0, keepdims=True) + 1e-8)
        np.testing.assert_array_equal(coupling_matrix(weights), expected)
