"""Plain YAML inheritance; training and probe share the same configuration."""

from pathlib import Path

import yaml


def merge(base, changes):
    result = dict(base)
    for key, value in changes.items():
        result[key] = (
            merge(result.get(key, {}), value) if isinstance(value, dict) else value
        )
    return result


def load_config(path):
    path = Path(path)
    values = yaml.safe_load(path.read_text())
    parents = values.pop("inherits", [])
    if isinstance(parents, str):
        parents = [parents]
    result = {}
    for parent in parents:
        result = merge(result, load_config(path.parent / parent))
    return merge(result, values)


def readout_settings(cfg):
    settings = dict(cfg["model"]["readout"])
    if settings["stitching_layer"] == "auto":
        settings["stitching_layer"] = (
            (Path(cfg["paths"]["stitch_init"]).parent / "best_stitch_layer.txt")
            .read_text()
            .strip()
        )
    return settings
