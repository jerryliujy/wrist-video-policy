"""Compose an RGB layout with a frozen tokenizer backend."""

from .base import FrozenVideoEncoder
from .wan import NativeWanTokenizer
from .diffusers import DiffusersTokenizer
from world_to_pose.generators import build_image_layout

TOKENIZERS = {"native_wan": NativeWanTokenizer, "diffusers": DiffusersTokenizer}


def build_encoder(config):
    settings = config["encoder"]
    return FrozenVideoEncoder(
        TOKENIZERS[settings["type"]](settings), build_image_layout(config["generator"])
    )
