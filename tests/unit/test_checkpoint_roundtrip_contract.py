import numpy as np
import torch
from sepsis_most.training import SepsisMOSTEnsemble,Standardiser,TrainingConfig
from sepsis_most.training.trainer import build_model

def test_frozen_checkpoint_roundtrip_preserves_predictions_and_metadata(tmp_path):
    torch.manual_seed(7)
    cfg=TrainingConfig.from_dict({"model":{"d_model":8,"d_state":2,"d_static":4,"expert_hidden":8,
                                          "tcn_dilations":[1],"dropout":0}})
    embeddings=np.zeros((6,2),np.float32)
    coupling=np.zeros((6,6),np.float32)
    model=build_model(7,2,2,embeddings,coupling,cfg)
    ensemble=SepsisMOSTEnsemble([model],Standardiser(np.zeros(7),np.ones(7),np.zeros(2),np.ones(2)),
                               embeddings,coupling,[6.,12.],cfg)
    X,S=np.ones((3,4,7),np.float32),np.ones((3,2),np.float32)
    expected=ensemble.predict(X,S,batch_size=2)
    path=tmp_path/"model.pt"
    ensemble.save(path)
    restored=SepsisMOSTEnsemble.load(path)
    actual=restored.predict(X,S,batch_size=2)
    for field in expected:
        np.testing.assert_array_equal(actual[field],expected[field])
    assert restored.config.to_dict() == cfg.to_dict()
    np.testing.assert_array_equal(restored.bin_edges,[6.,12.])
