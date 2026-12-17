import pytest
import torch
from torch.nn import functional as F

from sepsis_most.model.routing.kg_moe import KGMoE
from sepsis_most.objectives.specialisation import specialisation_loss


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_zero_route_probabilities_keep_finite_specialisation_loss_and_gradients(dtype):
    route = torch.tensor([[1., 0., 0., 0., 0., 0.]], dtype=dtype, requires_grad=True)
    severity = torch.zeros_like(route)
    result = specialisation_loss(route, severity)
    reference = F.kl_div(route.float().clamp_min(1e-8).log(), F.softmax(severity.float() * 2, -1), reduction="batchmean")
    assert result.dtype == torch.float32 and torch.isfinite(result)
    torch.testing.assert_close(result, reference)
    result.backward()
    assert torch.isfinite(route.grad).all()


def test_autocast_routing_retains_float32_probabilities_for_auxiliary_losses():
    torch.manual_seed(3)
    router = KGMoE(8, 3, d_hidden=12, dropout=0).eval()
    x, graph = torch.randn(2, 4, 8), torch.randn(2, 4, 3)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        shared, _, gate, route, balance = router(x, graph)
        loss = shared.square().mean() + specialisation_loss(route.mean(1), torch.zeros(2, 6)) + balance
    assert gate.dtype == route.dtype == torch.float32
    loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in router.parameters() if p.grad is not None)


def test_double_precision_specialisation_keeps_its_dtype():
    route = torch.full((2, 6), 1 / 6, dtype=torch.float64, requires_grad=True)
    result = specialisation_loss(route, torch.zeros_like(route))
    assert result.dtype == torch.float64
    result.backward()
    assert torch.isfinite(route.grad).all()
