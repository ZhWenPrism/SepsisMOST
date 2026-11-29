import numpy as np
import pytest
from sepsis_most.constants import N_ORGANS
from sepsis_most.graph.coupling.precedence import coupling_matrix


@pytest.mark.parametrize("shape", [(6,), (5, 5), (6, 7)])
def test_precedence_must_contain_a_square_organ_block(shape):
    with pytest.raises(ValueError, match="square matrix"):
        coupling_matrix(np.ones(shape))


@pytest.mark.parametrize("value", [-1., np.nan, np.inf])
def test_invalid_organ_weights_cannot_produce_coupling_biases(value):
    matrix = np.eye(N_ORGANS)
    matrix[0, 1] = value
    with pytest.raises(ValueError, match="finite and non-negative"):
        coupling_matrix(matrix)


def test_valid_larger_relation_matrix_keeps_column_normalization():
    matrix = np.arange((N_ORGANS + 2) ** 2).reshape(N_ORGANS + 2, -1)
    block = matrix[:N_ORGANS, :N_ORGANS].astype(np.float32)
    expected = block / (block.sum(0, keepdims=True) + 1e-8)
    np.testing.assert_array_equal(coupling_matrix(matrix), expected)
    np.testing.assert_array_equal(coupling_matrix(np.zeros((N_ORGANS, N_ORGANS))), 0)
