import numpy as np
import pytest
import torch

from test_inference_inputs import ensemble


class InvalidMember(torch.nn.Module):
    def __init__(self, fault):
        super().__init__()
        self.fault = fault

    def predict(self, x, s):
        cif = x.new_full((len(x), 6, 2), .25)
        prob = s.new_full((len(s), 3), .5)
        if self.fault == "rows": cif = cif[:1]
        if self.fault == "organs": cif = cif[:, :1]
        if self.fault == "bins": cif = cif[:, :, :1]
        if self.fault == "events": prob = prob[:, :1]
        if self.fault == "nan": cif[0, 0, 0] = float("nan")
        if self.fault == "inf": prob[0, 0] = float("inf")
        return cif, prob


@pytest.mark.parametrize("fault", ["rows", "organs", "bins", "events", "nan", "inf"])
def test_invalid_member_outputs_cannot_broadcast_or_enter_the_average(fault):
    model = ensemble([InvalidMember(fault)])
    with pytest.raises(ValueError, match="member predictions"):
        model.predict(np.zeros((3, 1, 7)), np.zeros((3, 2)))


def test_aligned_member_outputs_keep_the_existing_average():
    result = ensemble([InvalidMember(None)]).predict(
        np.zeros((3, 1, 7)), np.zeros((3, 2)), batch_size=2)
    np.testing.assert_array_equal(result["cif"], np.full((3, 6, 2), .25))
    np.testing.assert_array_equal(result["event_prob"], np.full((3, 3), .5))
