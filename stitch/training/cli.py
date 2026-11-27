"""Train the multi-source Stitch readout with python -m or torchrun."""

import argparse
import logging
import random
from pathlib import Path

import numpy as np
import torch

from ..checkpoints.weights import load_weights
from ..data.loader import DataModule
from ..models import StitchConfig, StitchModel
from ..models.encoders import build_encoder
from ..models.expert import WristExpert
from ..models.model import GripperOnlyStitch
from ..models.pretrained import load_vggt
from .config import load_config
from .objectives import StitchObjective
from .optimizer import build_optimizer
from .runtime import Runtime, configure_attention
from .trainer import Trainer


def build_model(cfg, resume=False):
    settings = dict(cfg["model"]["readout"])
    init = cfg["paths"].get("stitch_init")
    if settings["stitching_layer"] == "auto":
        settings["stitching_layer"] = (
            (Path(init).parent / "best_stitch_layer.txt").read_text().strip()
        )
    model_type = (
        GripperOnlyStitch
        if cfg["train"]["scope"] == "gripper_head_only"
        else StitchModel
    )
    model = model_type(
        StitchConfig(**settings), vggt=load_vggt(cfg["paths"]["expert_checkpoint"])
    )
    if init and not resume:
        model.stitch.load_state_dict(
            torch.load(init, map_location="cpu", weights_only=True)
        )
    scope = cfg["train"]["scope"]
    if scope == "gripper_head_only":
        if not resume:
            load_weights(model, cfg["paths"]["initial_checkpoint"])
        model.requires_grad_(False)
        model.gripper_head.requires_grad_(True)
    elif scope == "stitch_lora":
        for name, parameter in model.named_parameters():
            parameter.requires_grad_(
                name.startswith(
                    ("stitch.", "gripper_head.", "stitched.vggt.camera_head.")
                )
                or name
                in {
                    "stitched.vggt.aggregator.camera_token",
                    "stitched.vggt.aggregator.register_token",
                    "stitched.vggt.aggregator.patch_embed.cls_token",
                    "stitched.vggt.aggregator.patch_embed.register_tokens",
                    "stitched.vggt.aggregator.patch_embed.mask_token",
                }
                or ".lora_" in name
            )
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output-dir")
    parser.add_argument("--stitch-init", help="Connection weights from stitch-probe")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--checkpoint", help="Complete checkpoint directory; implies --resume"
    )
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    cfg = load_config(args.config)
    if args.output_dir:
        cfg["output_dir"] = args.output_dir
    if args.stitch_init:
        cfg["paths"]["stitch_init"] = args.stitch_init
        cfg["model"]["readout"]["stitching_layer"] = "auto"
    runtime = Runtime(args.device)
    configure_attention(cfg["model"]["sdpa_backend"])
    seed = cfg["train"]["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    resume = args.resume or args.checkpoint is not None
    model = build_model(cfg, resume).to(runtime.device)
    encoder = build_encoder(cfg).to(runtime.device)
    expert = WristExpert(cfg["paths"]["expert_checkpoint"]).to(runtime.device)
    objective = StitchObjective(cfg["loss"], model.config.gripper_activation, expert)
    optimizer = build_optimizer(model, cfg["optim"])
    data = DataModule(cfg, runtime.rank, runtime.world_size)
    try:
        Trainer(cfg, model, encoder, objective, optimizer, data, runtime).fit(
            resume, args.checkpoint
        )
    finally:
        runtime.close()


if __name__ == "__main__":
    main()
