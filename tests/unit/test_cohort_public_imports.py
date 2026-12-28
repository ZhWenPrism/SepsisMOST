import pickle
import numpy as np
from sepsis_most.training.data import CohortTensors,load_cohort,load_scoring_inputs

def test_public_cohort_loaders_and_tensor_roundtrip_keep_row_alignment(cohort_files):
    data=load_cohort(*cohort_files)
    X,S=load_scoring_inputs(*cohort_files)
    restored=pickle.loads(pickle.dumps(data))
    assert isinstance(restored,CohortTensors)
    assert restored.n_bins == data.n_bins
    np.testing.assert_array_equal(X,data.X)
    np.testing.assert_array_equal(S,data.S)
    for field in ("X","S","cause","etime","events","bin_edges"):
        np.testing.assert_array_equal(getattr(restored,field),getattr(data,field))
