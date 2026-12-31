import importlib.util
import numpy as np
import pytest
import torch
from training_cases import cohort


def test_cpu_batch_ownership_and_index_traversal_preserve_source_arrays():
    if not importlib.util.find_spec('sepsis_most.training.batching'):
        pytest.skip('cohort batch source has not been extracted')
    from sepsis_most.training.batching import CohortBatches
    data = cohort(n=5)
    original = data.X.copy()
    source = CohortBatches(data.X, data.S, data)
    data.X[:] = 99
    ids = np.array([0, 1, 2, 3, 4])
    expected = ids.copy()
    np.random.default_rng(7).shuffle(expected)
    batches = list(source.indices(ids, 2, True, np.random.default_rng(7)))
    np.testing.assert_array_equal(np.concatenate(batches), expected)
    np.testing.assert_array_equal(ids, np.arange(5))
    rows, x, s = source.features(np.array([0, 2]), torch.device('cpu'))
    np.testing.assert_array_equal(x.numpy(), original[[0, 2]])
    assert len(source.targets(rows, torch.device('cpu'))) == 6
    assert x.device.type == s.device.type == 'cpu'


def test_network_training_contract_remains_available():
    from sepsis_most.training import train_network
    assert callable(train_network)
