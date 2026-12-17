import numpy as np
import pytest

from test_inference_inputs import ensemble


def maps(y=(0., 1.)):
    return [(np.array([0., 1.]), np.array(y)) for _ in range(6)]


@pytest.mark.parametrize("y", [(-.1, .8), (.1, 1.2)])
def test_frozen_calibration_rejects_out_of_range_outputs(y):
    with pytest.raises(ValueError, match="probabilities"):
        ensemble(isotonic=maps(y))


@pytest.mark.parametrize("rows", [0, 2])
@pytest.mark.parametrize("invalid", ["range", "count"])
def test_mutated_calibration_is_checked_before_any_member_call(rows, invalid):
    fitted = ensemble(isotonic=maps())
    if invalid == "range":
        fitted.isotonic[0][1][-1] = 1.1
    else:
        fitted.isotonic.pop()
    with pytest.raises(ValueError, match="probabilities|one map"):
        fitted.predict(np.zeros((rows, 3, 7)), np.zeros((rows, 2)), calibrated=True)


def test_valid_probability_endpoints_and_uncalibrated_scoring_remain_available():
    fitted = ensemble(isotonic=maps())
    result = fitted.predict(np.zeros((2, 3, 7)), np.zeros((2, 2)), calibrated=True)
    np.testing.assert_array_equal(result["cif_7d_calibrated"], 0.)
    fitted.isotonic[0][1][-1] = 2.
    assert fitted.predict(np.zeros((2, 3, 7)), np.zeros((2, 2)))["cif"].shape == (2, 6, 2)
