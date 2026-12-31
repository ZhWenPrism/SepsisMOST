import pytest
import torch
from sepsis_most.model.heads.competing_risk import cr_decode, cumulative_incidence


@pytest.mark.parametrize("shape", [(2, 4), (2, 0, 3), (2, 5, 4)])
def test_invalid_time_or_state_axes_cannot_define_a_partial_distribution(shape):
    for decode in (cr_decode, cumulative_incidence):
        with pytest.raises(ValueError, match="shape"):
            decode(torch.zeros(shape))


def test_zero_cause_probability_and_empty_leading_batch_remain_supported():
    logits = torch.tensor([[[float("-inf"), 0., 0.]]])
    probabilities, _, _ = cr_decode(logits)
    torch.testing.assert_close(probabilities, torch.tensor([[[0., .5, .5]]]))
    torch.testing.assert_close(cumulative_incidence(logits), torch.zeros(1, 1))
    assert cumulative_incidence(torch.empty(0, 2, 3)).shape == (0, 2)
