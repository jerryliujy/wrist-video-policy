"""Portable YAML configuration; external assets are supplied explicitly."""

import os
from pathlib import Path
from string import Template

import yaml


def merge(base, override):
    result = dict(base)
    for key, value in override.items():
        result[key] = (
            merge(result[key], value)
            if isinstance(value, dict) and isinstance(result.get(key), dict)
            else value
        )
    return result


def load_config(path, *, expand_env=True):
    path = Path(path).expanduser().resolve()
    config = yaml.safe_load(path.read_text())
    parents = config.pop("inherits", [])
    if isinstance(parents, str):
        parents = [parents]
    result = {}
    for parent in parents:
        result = merge(result, load_config(path.parent / parent, expand_env=False))
    result = merge(result, config)
    # Expand after inheritance, so overridden parent paths need not be configured.
    if expand_env:
        result = expand_values(result)
    return result


def expand_values(value):
    if isinstance(value, dict):
        return {key: expand_values(item) for key, item in value.items()}
    if isinstance(value, list):
        return [expand_values(item) for item in value]
    return Template(value).substitute(os.environ) if isinstance(value, str) else value
