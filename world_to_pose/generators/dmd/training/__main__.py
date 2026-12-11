"""Prepare conditions or train a DMD student using a backbone adapter."""

import argparse
import os
from pathlib import Path

import torch
import torch.distributed as dist

from ....config import load_config
from .data import Conditions, prepare
from .flow import build_adapter
from .trainer import train


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for command in ("prepare", "train"):
        sub = commands.add_parser(command)
        sub.add_argument("--config", required=True)
        sub.add_argument("--cache", type=Path, required=True)
        sub.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
        if command == "prepare":
            sub.add_argument("--manifest", type=Path, required=True)
        else:
            sub.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cfg = load_config(args.config)
    adapter = build_adapter(cfg)
    device = torch.device(args.device, int(os.environ.get("LOCAL_RANK", 0)))
    if device.type == "cuda":
        torch.cuda.set_device(device)
    if args.command == "prepare":
        prepare(adapter, cfg["adapter"], args.manifest, args.cache, device)
        return
    dataset = Conditions(args.cache, cfg["adapter"])
    world = int(os.environ.get("WORLD_SIZE", 1))
    if world > 1:
        dist.init_process_group("nccl", device_id=device)
    try:
        train(
            adapter,
            dataset,
            cfg["training"],
            args.output,
            device,
            int(os.environ.get("RANK", 0)),
            world,
        )
    finally:
        if world > 1:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
