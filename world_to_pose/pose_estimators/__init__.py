"""Construct the selected pose estimators backend."""

from importlib import import_module

_BACKENDS = {"stitch": "StitchAdapter", "vggt": "VGGTAdapter"}


def build_pose_estimator(config):
    method = config["method"]
    module = import_module(f"{__name__}.{method}")
    return getattr(module, _BACKENDS[method])(config)
