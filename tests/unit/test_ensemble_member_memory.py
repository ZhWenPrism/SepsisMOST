import tracemalloc

import numpy as np
import torch

from sepsis_most.training import SepsisMOSTEnsemble,Standardiser,TrainingConfig
from test_inference_inputs import ensemble


class Member(torch.nn.Module):
    n_bins=32
    def __init__(self,bias):
        super().__init__()
        self.bias=bias

    def predict(self,x,s):
        return (torch.from_numpy(np.full((len(x),6,32),.2+self.bias,np.float32)),
                torch.from_numpy(np.full((len(x),3),.3+self.bias,np.float32)))


def test_large_member_ensembles_do_not_retain_all_batch_predictions():
    model=SepsisMOSTEnsemble(
        [Member(i*.001) for i in range(24)],
        Standardiser(np.zeros(7),np.ones(7),np.zeros(2),np.ones(2)),
        np.zeros((6,4)),np.eye(6),np.arange(1.,33.),TrainingConfig())
    x,s=np.zeros((1024,1,7),np.float32),np.zeros((1024,2),np.float32)
    model.predict(x[:1],s[:1])
    tracemalloc.start()
    try:
        result=model.predict(x,s,batch_size=1024)
        _,peak=tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak<10_000_000
    np.testing.assert_allclose(result["cif"],np.mean([np.float32(.2+i*.001) for i in range(24)]),atol=1e-7)
    assert result["cif"].dtype==np.float32


class ArrayMember(torch.nn.Module):
    n_bins=2
    def __init__(self,value,dtype):
        super().__init__()
        self.value,self.dtype=value,dtype

    def predict(self,x,s):
        return (torch.from_numpy(np.full((len(x),6,2),self.value,self.dtype)),
                torch.from_numpy(np.full((len(x),3),self.value,self.dtype)))


def test_running_means_keep_numpy_precision_for_mixed_and_integer_outputs():
    for dtypes in ((np.float32,)*8,(np.float64,)*3,(np.float32,np.float32,np.float64),(np.int8,np.float32),(np.int8,)*3):
        model=ensemble([ArrayMember(.1+i*.1,dtype) for i,dtype in enumerate(dtypes)])
        result=model.predict(np.zeros((3,1,7)),np.zeros((3,2)))
        expected=np.mean([np.full((3,6,2),.1+i*.1,dtype) for i,dtype in enumerate(dtypes)],axis=0)
        assert result["cif"].dtype==expected.dtype
        np.testing.assert_array_equal(result["cif"],expected)
