import pytest
import torch

from sepsis_most.model.encoders import SelectiveSSM, TCNBlock


def encoder(kind):
    torch.manual_seed(18)
    ssm = SelectiveSSM(8, d_state=3)
    return ssm if kind == "ssm" else torch.nn.Sequential(
        TCNBlock(8, 3, 1, dropout=0), TCNBlock(8, 3, 4, dropout=0), ssm)


@pytest.mark.parametrize("kind", ["ssm", "hybrid"])
@pytest.mark.parametrize("prefix", [1, 5, 9])
def test_temporal_prefix_is_independent_of_future_observations(kind, prefix):
    model = encoder(kind).eval()
    x = torch.randn(2, 12, 8)
    altered = x.clone()
    altered[:, prefix:] = torch.randn_like(altered[:, prefix:]) * 20
    with torch.no_grad():
        result = model(x)[:, :prefix]
        torch.testing.assert_close(result, model(altered)[:, :prefix])
        torch.testing.assert_close(result, model(x[:, :prefix]))


@pytest.mark.parametrize("kind", ["ssm", "hybrid"])
def test_prefix_gradients_do_not_reach_future_inputs(kind):
    model = encoder(kind).eval()
    x = torch.randn(2, 12, 8, requires_grad=True)
    model(x)[:, :5].square().sum().backward()
    assert torch.isfinite(x.grad).all()
    assert torch.count_nonzero(x.grad[:, :5]) > 0
    assert torch.count_nonzero(x.grad[:, 5:]) == 0


def test_scan_state_is_isolated_between_patients_and_calls():
    model = encoder("ssm").eval()
    x = torch.randn(3, 12, 8)
    with torch.no_grad():
        expected = model(x)
        for row in range(3):
            torch.testing.assert_close(expected[row:row + 1], model(x[row:row + 1]))
        model(torch.randn_like(x) * 10)
        torch.testing.assert_close(expected, model(x))
