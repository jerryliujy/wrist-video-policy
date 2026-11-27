"""Export an existing VGGT camera-pose Stitch checkpoint without its unused VAE."""

import argparse
from dataclasses import asdict
from pathlib import Path

import torch
import yaml

from ..models import StitchConfig
from ..training.config import load_config as read_training_config
from .weights import readout_state


def architecture_from_training(cfg):
    model = cfg["model"]
    settings = dict(model["readout"])
    if settings["stitching_layer"] == "auto":
        settings["stitching_layer"] = (
            (Path(cfg["paths"]["stitch_init"]).parent / "best_stitch_layer.txt")
            .read_text()
            .strip()
        )
    return StitchConfig(**settings)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--training-config", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    config = architecture_from_training(read_training_config(args.training_config))
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    state = torch.load(
        args.checkpoint, map_location="cpu", mmap=True, weights_only=True
    )
    torch.save(readout_state(state), output / "model.pt")
    (output / "architecture.yaml").write_text(
        yaml.safe_dump(asdict(config), sort_keys=False)
    )
    print(output)


if __name__ == "__main__":
    main()
