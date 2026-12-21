import pytest
import torch

from sepsis_most.objectives.competing_risks import cr_nll
from sepsis_most.objectives.ranking import ranking_loss


@pytest.mark.parametrize("value", [1e38, float("inf"), float("nan")])
def test_no_at_risk_likelihood_ignores_inactive_logits(value):
    logits = torch.full((2, 8, 3), value, requires_grad=True)
    loss = cr_nll(logits, torch.zeros(2, dtype=torch.long),
                  torch.zeros(2, dtype=torch.long), torch.zeros(2, dtype=torch.long))
    assert loss.item() == 0
    loss.backward()
    torch.testing.assert_close(logits.grad, torch.zeros_like(logits), rtol=0, atol=0)


def test_no_comparable_ranking_pairs_still_support_backward():
    risks = torch.full((3, 6), .5, requires_grad=True)
    loss = ranking_loss(risks, torch.ones(3, 6),
                        torch.zeros(3, 6), torch.ones(3, 6))
    assert loss.item() == 0
    loss.backward()
    torch.testing.assert_close(risks.grad, torch.zeros_like(risks), rtol=0, atol=0)


def test_empty_anchor_does_not_change_active_ranking_values_or_gradients():
    risks = torch.tensor([[.8] * 6, [.3] * 6], requires_grad=True)
    times = torch.tensor([[1.] * 6, [2.] * 6])
    events = torch.tensor([[1.] * 6, [0.] * 6])
    actual = ranking_loss(risks, times, events, torch.ones(2, 6), sigma=.2)
    expected = torch.exp(-(risks[0] - risks[1]) / .2).mean()
    torch.testing.assert_close(actual, expected)
    actual_grad = torch.autograd.grad(actual, risks, retain_graph=True)[0]
    expected_grad = torch.autograd.grad(expected, risks)[0]
    torch.testing.assert_close(actual_grad, expected_grad)
