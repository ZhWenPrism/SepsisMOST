import numpy as np
import pytest
import torch

from test_inference_inputs import DummyModel, ensemble


class Member(DummyModel):
    def __init__(self, curve=(.2, .4), probability=.5):
        super().__init__()
        self.curve = curve
        self.probability = probability

    def predict(self, x, s):
        return (x.new_tensor(self.curve).expand(len(x), 6, 2),
                s.new_full((len(s), 3), self.probability))


@pytest.mark.parametrize("curve,probability", [
    ((-.1, .4), .5), ((.2, 1.1), .5), ((.4, .2), .5),
    ((.2, .4), -.1), ((.2, .4), 1.1),
])
def test_invalid_member_cannot_be_hidden_by_ensemble_averaging(curve, probability):
    model = ensemble([Member(curve, probability), Member()])
    with pytest.raises(ValueError, match="probabilities"):
        model.predict(np.zeros((3, 2, 7)), np.zeros((3, 2)), batch_size=2)


def test_valid_curves_keep_values_and_row_order():
    model = ensemble([Member((.1, .3), .2), Member((.3, .5), .4)])
    output = model.predict(np.zeros((3, 2, 7)), np.zeros((3, 2)), batch_size=2)
    expected = np.mean([np.array([.1, .3], np.float32),
                        np.array([.3, .5], np.float32)], axis=0)
    np.testing.assert_array_equal(output["cif"], np.broadcast_to(expected, (3, 6, 2)))
    np.testing.assert_array_equal(output["event_prob"], np.full((3, 3), np.float32(.3)))


def test_unsigned_probability_curves_cannot_wrap_around_on_decrease():
    class ByteMember(DummyModel):
        def predict(self, x, s):
            return (torch.tensor([1, 0], dtype=torch.uint8).expand(len(x), 6, 2),
                    s.new_full((len(s), 3), .5))
    with pytest.raises(ValueError, match="probabilities"):
        ensemble([ByteMember()]).predict(np.zeros((2, 2, 7)), np.zeros((2, 2)))
