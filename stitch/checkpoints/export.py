"""Export an existing VGGT camera-pose Stitch checkpoint without its unused VAE."""

import argparse
from pathlib import Path

import torch
import yaml

from ..training.config import load_config, readout_settings
from .weights import readout_state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--training-config", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    config = load_config(args.training_config)
    config["model"]["readout"] = readout_settings(config)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    state = torch.load(
        args.checkpoint, map_location="cpu", mmap=True, weights_only=True
    )
    torch.save(readout_state(state), output / "model.pt")
    (output / "training_config.yaml").write_text(
        yaml.safe_dump(config, sort_keys=False)
    )
    print(output)


if __name__ == "__main__":
    main()
