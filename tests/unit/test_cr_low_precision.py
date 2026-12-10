import pytest
import torch

from sepsis_most.model.heads.competing_risk import cr_decode, cumulative_incidence
from sepsis_most.objectives.competing_risks import cr_nll


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_low_precision_decoding_matches_float32_reference(dtype):
    logits = torch.linspace(-4, 4, 72).reshape(3, 8, 3).to(dtype).requires_grad_()
    reference = logits.detach().float()
    for actual, expected in zip(cr_decode(logits), cr_decode(reference)):
        assert actual.dtype == torch.float32
        torch.testing.assert_close(actual, expected)
    cif = cumulative_incidence(logits)
    torch.testing.assert_close(cif, cumulative_incidence(reference))
    loss = cr_nll(logits, torch.tensor([0, 1, -1]), torch.tensor([7, 2, 6]),
                  torch.ones(3))
    assert loss.dtype == torch.float32
    loss.backward()
    assert torch.isfinite(logits.grad).all()


def test_float64_decoding_keeps_its_precision():
    assert cumulative_incidence(torch.zeros(1, 8, 3, dtype=torch.float64)).dtype == torch.float64
