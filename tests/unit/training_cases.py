import numpy as np
import torch
from torch import nn
from unittest.mock import Mock
from sepsis_most.training import trainer
from sepsis_most.training.config import TrainingConfig
from sepsis_most.training.data import CohortTensors

class TinyNetwork(nn.Module):
    def __init__(self,bins=2,failure=None):
        super().__init__()
        self.bias=nn.Parameter(torch.tensor(.1))
        self.bins,self.failure=bins,failure
    def forward(self,x,s):
        logits=self.bias.expand(len(x),6,self.bins,3).clone()
        if not self.training and self.failure is not None:
            logits[0,0,0]=self.failure
        return {"cr_logits":logits}

def cohort(n=4,t=4,f=7):
    return CohortTensors(
        X=np.zeros((n,t,f),np.float32),S=np.zeros((n,2),np.float32),
        atrisk=np.ones((n,6),np.int64),cause=np.full((n,6),-1,np.int64),
        ebin=np.zeros((n,6),np.int64),evt=np.zeros((n,6),np.int64),
        etime=np.ones((n,6),np.float32),events=np.zeros((n,3),np.int64),
        bin_edges=np.array([6.,12.]))

def configure(monkeypatch,failure=None):
    monkeypatch.setattr(trainer,"build_model",lambda f,p,k,*args:TinyNetwork(k,failure))
    monkeypatch.setattr(trainer,"joint_objective",lambda out,*args:out["cr_logits"].square().mean())
    metric=Mock(return_value=.75)
    monkeypatch.setattr(trainer,"mean_cause_specific_cindex",metric)
    config=TrainingConfig.from_dict({"optimisation":{"epochs":1,"batch_size":2},
                                     "augmentation":{"jitter":0}})
    return config,metric

def run(data,config,device="cpu"):
    return trainer.train_network(7,data.X,data.S,data,np.array([0,1]),np.array([2,3]),
                                 np.zeros((6,2),np.float32),np.zeros((6,6),np.float32),
                                 config,torch.device(device))
