import pytest
import torch
from sepsis_most.constants import N_RAW_CHANNELS
from sepsis_most.training.augment import jitter


@pytest.mark.parametrize("sigma", [-.1, float("nan"), float("inf")])
def test_invalid_jitter_scales_do_not_advance_the_random_state(sigma):
    state = torch.random.get_rng_state()
    with pytest.raises(ValueError, match="sigma"):
        jitter(torch.ones(2, 3, N_RAW_CHANNELS), torch.ones(2, 4), sigma)
    assert torch.equal(state, torch.random.get_rng_state())


@pytest.mark.parametrize("temporal,static", [
    ((2, 3), (2, 4)), ((2, 3, N_RAW_CHANNELS), (3, 4)),
    ((0, 3, N_RAW_CHANNELS), (0, 4)), ((2, 0, N_RAW_CHANNELS), (2, 4)),
    ((2, 3, N_RAW_CHANNELS - 1), (2, 4)),
])
def test_invalid_batch_grids_fail_before_augmentation(temporal, static):
    with pytest.raises(ValueError, match="aligned non-empty"):
        jitter(torch.ones(temporal), torch.ones(static), .1)


def test_valid_augmentation_preserves_the_seeded_formula_and_input_arrays():
    state = torch.random.get_rng_state()
    try:
        xb, sb = torch.ones(2, 3, N_RAW_CHANNELS + 2), torch.ones(2, 4)
        torch.manual_seed(23)
        noise = torch.randn_like(xb) * .1
        noise[:, :, :N_RAW_CHANNELS] *= .3
        expected_x = (xb + noise) * (1 + torch.randn(2, 1, 1) * .05)
        expected_s = sb * (1 + torch.randn(2, 1) * .05) + torch.randn_like(sb) * .05
        torch.manual_seed(23)
        actual_x, actual_s = jitter(xb, sb, .1)
        torch.testing.assert_close(actual_x, expected_x)
        torch.testing.assert_close(actual_s, expected_s)
        assert torch.equal(xb, torch.ones_like(xb)) and torch.equal(sb, torch.ones_like(sb))
    finally:
        torch.random.set_rng_state(state)
