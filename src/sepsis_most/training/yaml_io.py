"""Strict YAML mappings for training configuration."""
from collections.abc import Mapping
from pathlib import Path


def read_config_yaml(path):
    import yaml
    class ConfigLoader(yaml.SafeLoader):
        def construct_mapping(self, node, deep=False):
            keys = set()
            for key_node, _ in node.value:
                if key_node.tag == "tag:yaml.org,2002:merge":
                    continue
                key = self.construct_object(key_node, deep=deep)
                try:
                    if key in keys:
                        raise ValueError(f"duplicate configuration key: {key!r}")
                    keys.add(key)
                except TypeError as exc:
                    raise ValueError("configuration keys must be hashable") from exc
            return super().construct_mapping(node, deep=deep)

    def check_acyclic(value, active):
        if not isinstance(value, (dict, list)):
            return
        if id(value) in active:
            raise ValueError("configuration must not contain recursive aliases")
        active.add(id(value))
        for item in value.values() if isinstance(value, dict) else value:
            check_acyclic(item, active)
        active.remove(id(value))

    with open(Path(path), encoding="utf-8") as f:
        data = yaml.load(f, Loader=ConfigLoader)
    check_acyclic(data, set())
    if data is not None and not isinstance(data, Mapping):
        raise ValueError("training configuration must be a mapping")
    return {} if data is None else data
