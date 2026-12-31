import pytest
import torch
from sepsis_most.objectives import ranking_loss


@pytest.mark.parametrize("sigma", [0., -.1, float("nan"), float("inf"), True])
def test_invalid_ranking_temperatures_cannot_reverse_or_disable_pair_ordering(sigma):
    risk = torch.tensor([[.9] * 6, [.1] * 6], requires_grad=True)
    times = torch.tensor([[1.] * 6, [2.] * 6])
    event = torch.tensor([[1.] * 6, [0.] * 6])
    with pytest.raises(ValueError, match="sigma"):
        ranking_loss(risk, times, event, torch.ones_like(event), sigma)
    assert risk.grad is None


def test_positive_temperature_keeps_the_existing_pair_formula():
    risk = torch.tensor([[.9] * 6, [.1] * 6])
    times = torch.tensor([[1.] * 6, [2.] * 6])
    event = torch.tensor([[1.] * 6, [0.] * 6])
    actual = ranking_loss(risk, times, event, torch.ones_like(event), .2)
    torch.testing.assert_close(actual, torch.exp(torch.tensor(-4.)))
