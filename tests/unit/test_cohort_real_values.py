import numpy as np
import pytest
from conftest import synthetic_cohort
from test_cohort_validation import load

@pytest.mark.parametrize("field",["bin_edges","etime"])
def test_complex_times_cannot_be_silently_projected_onto_the_real_axis(tmp_path,field):
    temporal,static=synthetic_cohort(n=3)
    temporal["atrisk"][0,0]=1
    temporal[field]=temporal[field].astype(complex)+1j
    with pytest.raises(ValueError,match="real numeric"):
        load(tmp_path,temporal,static)

def test_real_double_time_arrays_retain_the_existing_cohort_contract(tmp_path):
    temporal,static=synthetic_cohort(n=3)
    temporal["etime"]=temporal["etime"].astype(np.float64)
    actual=load(tmp_path,temporal,static)
    np.testing.assert_array_equal(actual.etime,temporal["etime"].astype(np.float32))
