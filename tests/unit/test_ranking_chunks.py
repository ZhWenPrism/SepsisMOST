from unittest.mock import patch

import pytest
import torch

from sepsis_most.objectives.ranking import ranking_loss


def dense_reference(risk, times, events, mask, sigma):
    loss = risk.new_zeros(())
    count = 0
    for organ in range(6):
        active = mask[:, organ].bool()
        observed = events[:, organ].bool() & active
        if not observed.any() or active.sum() < 2:
            continue
        pairs = times[active, organ][None, :] > times[observed, organ][:, None]
        delta = risk[observed, organ][:, None] - risk[active, organ][None, :]
        loss = loss + torch.exp(-delta[pairs] / sigma).sum() / pairs.sum().clamp(min=1)
        count += 1
    return loss / max(count, 1)


@pytest.mark.parametrize("rows", [9, 513, 700])
def test_chunked_ranking_matches_dense_values_and_gradients(rows):
    generator = torch.Generator().manual_seed(12)
    risk = torch.rand(rows, 6, dtype=torch.float64, generator=generator, requires_grad=True)
    times = torch.randint(0, 10, (rows, 6), generator=generator)
    events = torch.rand(rows, 6, generator=generator) > .2
    mask = torch.rand(rows, 6, generator=generator) > .1
    events[:, 0] = False
    times[:, 1] = 0
    actual = ranking_loss(risk, times, events, mask, sigma=.3)
    expected = dense_reference(risk, times, events, mask, .3)
    torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(torch.autograd.grad(actual, risk)[0],
                               torch.autograd.grad(expected, risk)[0], rtol=1e-11, atol=1e-12)


def test_ranking_exponential_buffers_are_bounded_for_large_batches():
    rows = 700
    risk = torch.linspace(0, 1, rows).repeat(6, 1).T
    times = torch.arange(rows).repeat(6, 1).T
    flags = torch.ones(rows, 6, dtype=torch.bool)
    exponential = torch.exp
    sizes = []

    def bounded(values):
        sizes.append(values.numel())
        assert values.numel() <= 256 * rows
        return exponential(values)

    with patch("sepsis_most.objectives.ranking.torch.exp", side_effect=bounded):
        assert torch.isfinite(ranking_loss(risk, times, flags, flags))
    assert len(sizes) > 6
