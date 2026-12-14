import numpy as np
import torch

from sepsis_most.model import SepsisMOST


def configured_model():
    torch.manual_seed(61)
    model = SepsisMOST(
        7, 2, np.zeros((6, 3), np.float32), np.zeros((6, 6), np.float32),
        n_bins=2, d_model=8, d_state=2, d_static=4, expert_hidden=12,
        tcn_dilations=(1,), top_k=1, dropout=0).eval()
    with torch.no_grad():
        model.moe.gate.weight.zero_()
        model.moe.gate.bias.fill_(-100)
        model.moe.gate.bias[0] = 100
        model.moe.kg_gate.weight.zero_()
        model.heads[5].weight.fill_(.1)
    return model


def test_unrouted_organ_expert_retains_its_own_prediction_path():
    model = configured_model()
    x, s = torch.randn(2, 4, 7), torch.randn(2, 2)
    with torch.no_grad():
        before = model(x, s)
        assert torch.count_nonzero(before["gate"][:, 5]) == 0
        model.moe.experts[5][-1].bias.add_(1)
        after = model(x, s)
    assert not torch.allclose(before["cr_logits"][:, 5], after["cr_logits"][:, 5])
    torch.testing.assert_close(before["cr_logits"][:, :5], after["cr_logits"][:, :5])
    torch.testing.assert_close(before["event_logits"], after["event_logits"])
    torch.testing.assert_close(before["route"], after["route"])


def test_an_unrouted_expert_learns_from_its_organ_head():
    model = configured_model()
    x, s = torch.randn(2, 4, 7), torch.randn(2, 2)
    out = model(x, s)
    out["cr_logits"][:, 5].sum().backward()
    gradient = model.moe.experts[5][-1].bias.grad
    assert gradient is not None and torch.isfinite(gradient).all()
    assert torch.count_nonzero(gradient) == gradient.numel()


def test_shared_event_loss_does_not_use_an_unrouted_expert():
    model = configured_model()
    out = model(torch.randn(2, 4, 7), torch.randn(2, 2))
    out["event_logits"].sum().backward()
    gradient = model.moe.experts[5][-1].bias.grad
    assert gradient is not None
    assert torch.count_nonzero(gradient) == 0
