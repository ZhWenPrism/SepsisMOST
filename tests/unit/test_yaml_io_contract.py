import importlib.util
import pytest
from sepsis_most.training.config import TrainingConfig


def test_yaml_merges_and_factory_defaults_remain_consistent(tmp_path):
    path = tmp_path / 'config.yaml'
    path.write_text('optimisation:\n  <<: &defaults {epochs: 2, batch_size: 4}\n  patience: 1\n', encoding='utf-8')
    actual = TrainingConfig.from_yaml(path).to_dict()
    expected = TrainingConfig.from_dict({'optimisation': {'epochs': 2, 'batch_size': 4, 'patience': 1}}).to_dict()
    assert actual == expected
    if importlib.util.find_spec('sepsis_most.training.yaml_io'):
        from sepsis_most.training.yaml_io import read_config_yaml
        assert read_config_yaml(path)['optimisation'] == {'epochs': 2, 'batch_size': 4, 'patience': 1}


def test_duplicate_keys_still_fail_before_configuration_construction(tmp_path):
    path = tmp_path / 'config.yaml'
    path.write_text('seeds: [1]\nseeds: [2]\n', encoding='utf-8')
    with pytest.raises(ValueError, match='duplicate'):
        TrainingConfig.from_yaml(path)
