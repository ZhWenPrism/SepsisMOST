import numpy as np
import pytest

from sepsis_most.training import Standardiser


def standardiser(dtype=float):
    return Standardiser(np.array([10,20],dtype=dtype),np.ones(2,dtype=dtype),
                        np.array([5],dtype=dtype),np.ones(1,dtype=dtype))


@pytest.mark.parametrize("method",["transform","transform_for_scoring"])
@pytest.mark.parametrize("X,S",[
    (np.zeros((3,2)),np.zeros((3,1))),
    (np.zeros((3,2,2)),np.zeros((1,1))),
    (np.zeros((3,2,1)),np.zeros((3,1))),
    (np.zeros((3,2,2)),np.zeros((3,2))),
    (np.zeros((3,2,2),complex),np.zeros((3,1))),
])
def test_transforms_reject_silent_row_and_feature_broadcasting(method,X,S):
    with pytest.raises(ValueError,match="inputs|real numeric"):
        getattr(standardiser(),method)(X,S)


def test_integer_statistics_do_not_wrap_before_division():
    X=np.zeros((2,1,2),dtype=np.uint8)
    S=np.zeros((2,1),dtype=np.uint8)
    Xn,Sn=standardiser(np.uint8).transform(X,S)
    np.testing.assert_array_equal(Xn,np.broadcast_to([-10.,-20.],X.shape))
    np.testing.assert_array_equal(Sn,-5.)


def test_float32_and_empty_rows_keep_their_shapes_and_output_dtype():
    model=standardiser(np.float32)
    Xn,Sn=model.transform(np.zeros((0,2,2),np.float32),np.zeros((0,1),np.float32))
    assert Xn.shape==(0,2,2) and Sn.shape==(0,1)
    assert Xn.dtype==Sn.dtype==np.float32
