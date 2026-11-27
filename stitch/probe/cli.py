"""Search DINO injection layers and write a fitted Stitch initializer."""

import argparse
import random

import numpy as np
import torch

from ..data.loader import DataModule
from ..models.encoders import build_encoder
from ..models.pretrained import load_vggt
from ..training.config import load_config
from .runner import LayerProbe


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--batches", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--max-blocks", type=int, default=24)
    parser.add_argument("--max-rows", type=int, default=300000)
    parser.add_argument("--ridge", type=float, default=1e-4)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    cfg = load_config(args.config)
    cfg["train"]["batch_size"] = args.batch_size
    random.seed(cfg["train"]["seed"])
    np.random.seed(cfg["train"]["seed"])
    torch.manual_seed(cfg["train"]["seed"])
    encoder = build_encoder(cfg).to(args.device)
    backbone = (
        load_vggt(cfg["paths"]["expert_checkpoint"])
        .to(args.device)
        .eval()
        .requires_grad_(False)
    )
    loader = DataModule(cfg).train_dataloader()
    LayerProbe(cfg, encoder, backbone, args.device).run(
        loader,
        args.out_dir,
        batches=args.batches,
        max_blocks=args.max_blocks,
        max_rows=args.max_rows,
        ridge=args.ridge,
    )


if __name__ == "__main__":
    main()
