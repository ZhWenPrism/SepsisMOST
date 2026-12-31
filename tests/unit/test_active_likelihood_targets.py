import pytest
import torch
from sepsis_most.objectives import cr_nll


@pytest.mark.parametrize("field,value", [("cause", -2), ("cause", 2), ("ebin", -1), ("atrisk", -1.)])
def test_invalid_labels_cannot_select_a_different_likelihood_state(field, value):
    labels = {"cause": torch.tensor([0]), "ebin": torch.tensor([0]), "atrisk": torch.ones(1)}
    labels[field][0] = value
    with pytest.raises(ValueError, match=field):
        cr_nll(torch.zeros(1, 2, 3), **labels)


def test_masked_placeholder_labels_remain_ignored_and_differentiable():
    logits = torch.zeros(2, 2, 3, requires_grad=True)
    actual = cr_nll(logits, torch.tensor([0, -99]), torch.tensor([1, -99]), torch.tensor([1., 0.]))
    expected = cr_nll(logits[:1], torch.tensor([0]), torch.tensor([1]), torch.ones(1))
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    actual.backward()
    assert torch.equal(logits.grad[1], torch.zeros_like(logits.grad[1]))
