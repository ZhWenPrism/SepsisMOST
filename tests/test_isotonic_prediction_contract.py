import numpy as np
import pytest
from sepsis_most.training.calibration import isotonic_apply


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_nonfinite_scores_cannot_be_clamped_to_valid_calibrated_probabilities(value):
    with pytest.raises(ValueError, match="predictions must be finite"):
        isotonic_apply([0., 1.], [.2, .8], [0., value, 1.])


def test_finite_scalar_and_multidimensional_queries_keep_interpolation_and_clamping():
    knots, values = [0., .5, 1.], [.1, .4, .9]
    x = np.array([[-1., .25], [.75, 2.]])
    np.testing.assert_array_equal(isotonic_apply(knots, values, x), np.interp(x, knots, values))
    assert isotonic_apply(knots, values, .5) == .4
