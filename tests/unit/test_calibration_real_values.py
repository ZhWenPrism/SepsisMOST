import numpy as np
import pytest
from sepsis_most.training.calibration import isotonic_fit,isotonic_apply

@pytest.mark.parametrize("field",["fit_x","fit_y","knots_x","knots_y","prediction"])
def test_complex_calibration_values_cannot_silently_lose_their_imaginary_part(field):
    x,y=np.array([.1,.9]),np.array([0.,1.])
    with pytest.raises(ValueError,match="real"):
        if field=="fit_x":
            isotonic_fit(x+1j,y)
        elif field=="fit_y":
            isotonic_fit(x,y+1j)
        else:
            isotonic_apply(x+1j if field=="knots_x" else x,
                           y+1j if field=="knots_y" else y,
                           np.array([.5+1j]) if field=="prediction" else np.array([.5]))

def test_real_calibration_ties_and_interpolation_keep_their_values():
    x,y=isotonic_fit([.1,.1,.9],[0.,1.,1.])
    np.testing.assert_array_equal(x,[.1,.9])
    np.testing.assert_array_equal(y,[.5,1.])
    np.testing.assert_array_equal(isotonic_apply(x,y,[0.,.5,1.]),[.5,.75,1.])
