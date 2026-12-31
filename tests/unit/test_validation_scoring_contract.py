import importlib.util
import numpy as np
import pytest
import torch
from sepsis_most.evaluation.discrimination import mean_cause_specific_cindex
from training_cases import TinyNetwork, cohort


def test_validation_scoring_keeps_row_order_and_runs_without_gradients():
    if not importlib.util.find_spec('sepsis_most.training.validation'):
        pytest.skip('validation scoring has not been extracted')
    from sepsis_most.training.batching import CohortBatches
    from sepsis_most.training.validation import validation_cindex
    data = cohort()
    data.etime[:] = np.array([1., 2., 3., 4.])[:, None]
    data.evt[0] = 1
    source = CohortBatches(data.X, data.S, data)
    ids = np.array([3, 0, 2, 1])
    captured = []
    def metric(predictions, times, events, at_risk):
        assert not torch.is_grad_enabled()
        np.testing.assert_array_equal(times, data.etime[ids])
        captured.append(predictions)
        return mean_cause_specific_cindex(predictions, times, events, at_risk)
    score = validation_cindex(TinyNetwork(), source, source.indices(ids, 3, False, np.random.default_rng(7)),
                              data, ids, torch.device('cpu'), metric=metric)
    assert score == .5
    assert captured[0].shape == (4, 6)


def test_training_entry_point_still_accepts_model_selection_callbacks():
    from sepsis_most.training import trainer
    assert callable(trainer.mean_cause_specific_cindex)
