import pytest
from sepsis_most.training import TrainingConfig


@pytest.mark.parametrize("content", [
    "model: {d_model: 16}\nmodel: {d_model: 32}",
    "model: {d_model: 16, d_model: 32}",
    "seeds: [1]\nseeds: [2]",
    "model: &recursive {d_model: *recursive}",
])
def test_ambiguous_or_recursive_yaml_is_rejected(tmp_path, content):
    path = tmp_path / "config.yaml"
    path.write_text(content, encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate|recursive"):
        TrainingConfig.from_yaml(path)


def test_merge_defaults_and_shared_aliases_remain_supported(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text("model: {<<: &base {d_model: 16}, d_model: 32}\n"
                    "optimisation: {epochs: 2}", encoding="utf-8")
    cfg = TrainingConfig.from_yaml(path)
    assert cfg.model.d_model == 32 and cfg.optimisation.epochs == 2
    path.write_text("model: {tcn_dilations: &values [1, 2]}\nseeds: *values",
                    encoding="utf-8")
    assert TrainingConfig.from_yaml(path).seeds == (1, 2)
