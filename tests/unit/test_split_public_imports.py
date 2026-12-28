import numpy as np
import pytest
from sepsis_most.training.data import stratified_split,validate_split_indices

def test_seeded_row_partitions_keep_full_coverage_and_disjointness():
    outcome=np.tile([0,1],40)
    first=stratified_split(outcome,seed=7)
    second=stratified_split(outcome,seed=7)
    checked=validate_split_indices(len(outcome),*first)
    np.testing.assert_array_equal(np.sort(np.concatenate(checked)),np.arange(len(outcome)))
    for left,right in zip(first,second):
        np.testing.assert_array_equal(left,right)
    with pytest.raises(ValueError,match="overlapping"):
        validate_split_indices(4,np.array([0,1]),np.array([1,2]),np.array([3]))
