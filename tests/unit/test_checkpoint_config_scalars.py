import io

import numpy as np
import pytest
import torch

from sepsis_most.training import TrainingConfig


@pytest.mark.parametrize("section,field,value", [
    ("optimisation", "epochs", np.int64(2)),
    ("optimisation", "learning_rate", np.float32(.002)),
    ("augmentation", "jitter", np.float32(.1)),
    ("model", "dropout", np.float32(.2)),
    ("loss", "rank", np.float32(.15)),
    ("data", "split_seed", np.int64(42)),
])
def test_numeric_configuration_is_safe_to_reload(section, field, value):
    config = TrainingConfig.from_dict({section: {field: value}})
    plain = config.to_dict()
    assert type(plain[section][field]) in (int, float)
    checkpoint = io.BytesIO()
    torch.save({"config": plain}, checkpoint)
    checkpoint.seek(0)
    restored = torch.load(checkpoint, weights_only=True)
    assert restored["config"][section][field] == float(value)
    assert TrainingConfig.from_dict(restored["config"]) == config
