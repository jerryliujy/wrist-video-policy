"""Construct the selected generators backend."""

from importlib import import_module

_BACKENDS = {
    "dmd.vpp2_stage1": "Vpp2DMDAdapter",
    "dmd.vera_droid": "VERADMDAdapter",
    "vera": "VERAAdapter",
    "vpp2": "VPP2Adapter",
    "cosmos3_nano": "Cosmos3NanoAdapter",
}


def generator_class(config):
    method = config["method"]
    module = import_module(f"{__name__}.{method}")
    return getattr(module, _BACKENDS[method])


def build_generator(config):
    return generator_class(config)(config)


def build_image_layout(config):
    return generator_class(config).image_layout()
