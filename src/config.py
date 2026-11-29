from pathlib import Path

import yaml


def load_config(path):
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def apply_overrides(config, items):
    for item in items:
        key, separator, value = item.partition("=")
        *parents, leaf = key.split(".")
        node = config
        for part in parents:
            node = node.get(part) if isinstance(node, dict) else None
        if not separator or not isinstance(node, dict) or leaf not in node:
            raise ValueError(f"Override must name an existing key as key.path=value: {item!r}")
        node[leaf] = yaml.safe_load(value)
    return config
