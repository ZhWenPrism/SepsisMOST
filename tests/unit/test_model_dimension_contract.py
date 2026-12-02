import numpy as np
import pytest

from sepsis_most.training.config import ModelConfig, TrainingConfig


@pytest.mark.parametrize("values", [
    {"d_model": 0}, {"d_state": 0}, {"d_state": -1}, {"d_static": 0},
    {"expert_hidden": 0}, {"kernel_size": 0}, {"d_model": True},
    {"d_state": 1.5}, {"tcn_dilations": [1, 0]}, {"tcn_dilations": [1, -1]},
    {"tcn_dilations": [1.5]}, {"tcn_dilations": "1,2"},
    {"top_k": 0}, {"top_k": 7}, {"top_k": True},
])
def test_invalid_architecture_settings_fail_before_network_construction(values):
    with pytest.raises(ValueError):
        ModelConfig(**values)
    with pytest.raises(ValueError):
        TrainingConfig.from_dict({"model": values})


def test_integer_scalars_and_explicit_empty_tcn_stack_remain_supported():
    cfg = ModelConfig(d_model=np.int64(8), d_state=np.int32(2),
                      tcn_dilations=[np.int64(1), 2], top_k=np.int64(1))
    assert cfg.d_model == 8 and type(cfg.d_model) is int
    assert cfg.tcn_dilations == (1, 2)
    assert ModelConfig(tcn_dilations=()).tcn_dilations == ()
    assert TrainingConfig.from_dict(TrainingConfig().to_dict()) == TrainingConfig()
