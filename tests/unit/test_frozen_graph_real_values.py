import numpy as np
import pytest
from test_inference_inputs import DummyModel
from sepsis_most.training import SepsisMOSTEnsemble,Standardiser,TrainingConfig

@pytest.mark.parametrize("field",["organ_embeddings","coupling","bin_edges"])
def test_complex_frozen_metadata_cannot_be_silently_reinterpreted(field):
    values={"organ_embeddings":np.zeros((6,4)),"coupling":np.eye(6),"bin_edges":np.array([6.,12.])}
    values[field]=values[field].astype(complex)+1j
    with pytest.raises(ValueError,match="real numeric"):
        SepsisMOSTEnsemble([DummyModel()],Standardiser(np.zeros(7),np.ones(7),np.zeros(2),np.ones(2)),
                           config=TrainingConfig(),**values)

def test_real_graph_metadata_remains_owned_by_the_frozen_ensemble():
    embeddings=np.zeros((6,4))
    model=SepsisMOSTEnsemble([DummyModel()],Standardiser(np.zeros(7),np.ones(7),np.zeros(2),np.ones(2)),
                            embeddings,np.eye(6),[6.,12.],TrainingConfig())
    embeddings[0,0]=9
    assert model.organ_embeddings[0,0] == 0
