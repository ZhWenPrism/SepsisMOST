import pytest
import torch

from sepsis_most.objectives import joint
from sepsis_most.objectives.competing_risks import cr_nll


def test_disabled_auxiliaries_do_not_contaminate_the_primary_loss(monkeypatch):
    logits = torch.zeros(2, 6, 3, 3, requires_grad=True)
    out = {"cr_logits": logits, "load_balance": torch.tensor(float("nan"))}
    labels = torch.zeros(2, 6, dtype=torch.long)
    atrisk = torch.ones_like(labels)
    def forbidden(*args, **kwargs):
        pytest.fail("a disabled auxiliary objective was evaluated")
    for name in ("cumulative_incidence", "ranking_loss", "specialisation_loss"):
        monkeypatch.setattr(joint, name, forbidden)
    monkeypatch.setattr(joint.F, "binary_cross_entropy_with_logits", forbidden)
    loss = joint.joint_objective(out, labels, labels, atrisk, None, None, None, None,
                                joint.LossWeights(rank=0, syn=0, lb=0, spec=0))
    expected = sum(cr_nll(logits[:, k], labels[:, k], labels[:, k], atrisk[:, k])
                   for k in range(6))
    torch.testing.assert_close(loss, expected)
    loss.backward()
    assert torch.isfinite(logits.grad).all()


def test_zero_rank_weight_avoids_overflow_from_unused_ranking():
    logits = torch.zeros(2, 6, 1, 3, requires_grad=True)
    with torch.no_grad():
        logits[0, :, 0, 0] = -10
        logits[1, :, 0, 0] = 10
    label = torch.zeros(2, 6, dtype=torch.long)
    loss = joint.joint_objective(
        {"cr_logits": logits, "load_balance": torch.tensor(0.),
         "event_logits": torch.zeros(2, 3), "route": torch.full((2, 6), 1 / 6)},
        label, label, torch.ones_like(label),
        torch.tensor([[1.] * 6, [2.] * 6]), torch.ones_like(label), torch.zeros(2, 3), torch.zeros(2, 6),
        joint.LossWeights(rank=0, rank_sigma=1e-4, syn=0, lb=0, spec=0))
    assert torch.isfinite(loss)
    loss.backward()
    assert torch.isfinite(logits.grad).all()
