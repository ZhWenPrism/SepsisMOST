import numpy as np
import pytest
import torch

from conftest import synthetic_cohort
from sepsis_most.training import CohortTensors, TrainingConfig
from sepsis_most.training import trainer as module


class BadGradient(torch.autograd.Function):
    @staticmethod
    def forward(ctx, value):
        return value.clone()

    @staticmethod
    def backward(ctx, gradient):
        return gradient * float("inf")


@pytest.mark.parametrize("failure,error", [("loss", ValueError), ("gradient", RuntimeError)])
def test_bad_training_batch_does_not_reach_optimizer_step(monkeypatch, failure, error):
    temporal, static = synthetic_cohort(n=8)
    data = CohortTensors(
        X=temporal["X"], S=static["S"], atrisk=temporal["atrisk"].astype(np.int64),
        cause=temporal["cause"].astype(np.int64), ebin=temporal["ebin"].astype(np.int64),
        evt=temporal["evt"].astype(np.int64), etime=temporal["etime"],
        events=np.zeros((8, 3)), bin_edges=temporal["bin_edges"])
    cfg = TrainingConfig.from_dict({
        "model": {"d_model": 16, "d_state": 4, "d_static": 8, "expert_hidden": 16,
                  "tcn_dilations": [1]},
        "augmentation": {"jitter": 0.},
        "optimisation": {"epochs": 1}})
    updates = []
    original = torch.optim.AdamW.step

    def step(optimizer, *args, **kwargs):
        updates.append(True)
        return original(optimizer, *args, **kwargs)

    def objective(out, *args):
        logits = out["cr_logits"]
        return (logits.sum() * float("nan") if failure == "loss"
                else BadGradient.apply(logits).sum())

    monkeypatch.setattr(torch.optim.AdamW, "step", step)
    monkeypatch.setattr(module, "joint_objective", objective)
    monkeypatch.setattr(module, "mean_cause_specific_cindex", lambda *args: .6)
    with pytest.raises(error):
        module.train_network(3, data.X, data.S, data, np.arange(6), np.arange(6, 8),
                             np.zeros((6, 4), np.float32), np.eye(6, dtype=np.float32),
                             cfg, torch.device("cpu"))
    assert updates == []
