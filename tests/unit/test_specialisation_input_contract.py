import pytest
import torch
from sepsis_most.objectives import specialisation_loss


@pytest.mark.parametrize("fault", ["temperature", "negative", "mass", "shape", "nonfinite"])
def test_invalid_inputs_cannot_produce_a_negative_or_reversed_kl_objective(fault):
    route, severity, tau = torch.full((2, 6), 1 / 6), torch.zeros(2, 6), 2.
    if fault == "temperature": tau = -2.
    elif fault == "negative": route[0, 0] = -.1
    elif fault == "mass": route[:] = .5
    elif fault == "shape": route = torch.ones(2, 1)
    else: severity[0, 0] = float("nan")
    with pytest.raises(ValueError):
        specialisation_loss(route, severity, tau)


def test_normalized_probabilities_keep_the_published_kl_formula():
    severity = torch.tensor([[1., 0., 2., 0., 3., 0.]])
    target = torch.softmax(2 * severity, -1)
    actual = specialisation_loss(target, severity)
    assert abs(actual.item()) < 1e-6


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float64])
def test_normalized_low_precision_routes_preserve_the_loss_formula(dtype):
    route = torch.full((2, 6), 1 / 6, dtype=dtype, requires_grad=True)
    severity = torch.zeros_like(route)
    promoted = route.float() if dtype in (torch.float16, torch.bfloat16) else route
    expected = torch.nn.functional.kl_div(promoted.clamp_min(1e-8).log(), torch.full_like(promoted, 1 / 6), reduction="batchmean")
    actual = specialisation_loss(route, severity)
    torch.testing.assert_close(actual, expected)
    actual.backward()
    assert torch.isfinite(route.grad).all()
