import numpy as np
import pytest

from conftest import synthetic_cohort
from test_inference_inputs import ensemble
from sepsis_most.training import Standardiser, load_cohort
from sepsis_most.training.data import load_scoring_inputs


@pytest.mark.parametrize("field", ["X", "S"])
@pytest.mark.parametrize("dtype", ["complex64", "U16"])
def test_archives_reject_lossy_feature_coercion(tmp_path, field, dtype):
    temporal, static = synthetic_cohort(n=3)
    arrays = temporal if field == "X" else static
    arrays[field] = arrays[field].astype(dtype)
    if dtype == "complex64":
        arrays[field].flat[0] += 2j
    tp, sp = tmp_path / "temporal.npz", tmp_path / "static.npz"
    np.savez(tp, **temporal)
    np.savez(sp, **static)
    for loader in (load_cohort, load_scoring_inputs):
        with pytest.raises(ValueError, match="real numeric"):
            loader(tp, sp)


@pytest.mark.parametrize("field", ["X", "S"])
def test_direct_prediction_and_fitting_reject_complex_features(field):
    x, s = np.zeros((3, 2, 7)), np.zeros((3, 2))
    if field == "X":
        x = x.astype(complex) + 1j
    else:
        s = s.astype(complex) + 1j
    with pytest.raises(ValueError, match="real numeric"):
        ensemble().predict(x, s)
    with pytest.raises(ValueError, match="real numeric"):
        Standardiser.fit(x, s, [0, 1])
