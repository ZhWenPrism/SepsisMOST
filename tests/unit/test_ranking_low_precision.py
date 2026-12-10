import pytest
import torch

from sepsis_most.objectives.ranking import ranking_loss


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_ranking_exponential_uses_float32_before_reduction(dtype):
    risk = torch.tensor([[0.] * 6, [1.] * 6], dtype=dtype)
    times = torch.tensor([[1.] * 6, [2.] * 6])
    event = torch.tensor([[1] * 6, [0] * 6])
    actual = ranking_loss(risk, times, event, torch.ones_like(event), sigma=.08)
    expected = ranking_loss(risk.float(), times, event, torch.ones_like(event), sigma=.08)
    assert actual.dtype == torch.float32
    assert torch.isfinite(actual)
    torch.testing.assert_close(actual, expected)


def test_float32_ranking_retains_its_gradients():
    risk = torch.tensor([[.2] * 6, [.3] * 6], requires_grad=True)
    times = torch.tensor([[1.] * 6, [2.] * 6])
    event = torch.tensor([[1] * 6, [0] * 6])
    ranking_loss(risk, times, event, torch.ones_like(event)).backward()
    assert torch.isfinite(risk.grad).all() and risk.grad.abs().sum() > 0
