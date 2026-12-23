import numpy as np
import pytest
import torch

from test_inference_inputs import ensemble


class Member(torch.nn.Module):
    n_bins=2
    def __init__(self,dtype):
        super().__init__()
        self.dtype=dtype

    def predict(self,x,s):
        return (torch.full((len(x),6,2),.2,dtype=self.dtype,device=x.device),
                torch.full((len(x),3),.3,dtype=self.dtype,device=x.device))


@pytest.mark.parametrize("dtype",[torch.float16,torch.bfloat16,torch.float64])
def test_member_predictions_can_be_aggregated_without_losing_supported_dtypes(dtype):
    result=ensemble([Member(dtype)]).predict(np.zeros((3,1,7)),np.zeros((3,2)),batch_size=2)
    expected_dtype=np.float64 if dtype==torch.float64 else np.float32
    assert result["cif"].dtype==result["event_prob"].dtype==expected_dtype
    np.testing.assert_array_equal(result["cif"],torch.tensor(.2,dtype=dtype).double().item())
    np.testing.assert_array_equal(result["event_prob"],torch.tensor(.3,dtype=dtype).double().item())


@pytest.mark.parametrize("dtype",[torch.complex64,torch.complex128])
def test_complex_member_outputs_are_rejected_before_real_valued_accumulation(dtype):
    with pytest.raises(ValueError,match="member predictions"):
        ensemble([Member(dtype)]).predict(np.zeros((1,1,7)),np.zeros((1,2)))
