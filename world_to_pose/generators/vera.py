"""VERA video sampling only; no motion tracker, inverse dynamics or robot policy."""

import numpy as np
from PIL import Image
import torch

from stitch.data.transforms.images import CenterCropResize
from stitch.data.transforms.layouts import VERALayout

from ..sample_schema import FutureImageGenerationResult, TemporalMetadata


def prepare_context(images, camera_order, height, view_width):
    """Training's per-view cover resize + center crop, then horizontal tiling."""
    tiles = []
    for name in camera_order:
        image = torch.from_numpy(np.array(images[name].convert("RGB"), copy=True))
        image = image.permute(2, 0, 1).float().div(255)[None]
        tiles.append(CenterCropResize().resize(image, (height, view_width)))
    return torch.cat(tiles, dim=-1)[None].mul(2).sub(1)  # B,T,C,H,W


class VERABackend:
    @staticmethod
    def pipeline_class():
        from vera.video_model.link.wan_pipeline import WanPipeline

        return WanPipeline

    def __init__(self, config):
        from omegaconf import OmegaConf

        algorithm = OmegaConf.load(config["model_config_path"])
        # Geometry is explicit and must match the chosen checkpoint's training.
        model = config["model"]
        algorithm.height = int(model["height"])
        algorithm.width = int(model["width"])
        algorithm.vae_num_views = len(model["view_layout"])
        self.pipeline = self.pipeline_class()(
            algorithm,
            ckpt_path=config["checkpoint_path"],
            device=model["device"],
            dtype=torch.bfloat16,
        )

    def generate(self, context, instruction):
        from vera.video_model.link.pipeline_base import VideoCondition, GenerationConfig

        return self.pipeline.generate(
            VideoCondition(context_frames=context, text=instruction),
            GenerationConfig(decode_outputs=["latents", "rgb"]),
        )


class VERAAdapter:
    backend_class = VERABackend

    @staticmethod
    def image_layout():
        return VERALayout()

    def __init__(self, config, *, backend=None):
        self.config = config
        self.layout = self.image_layout()
        self.camera_order = tuple(config["model"]["view_layout"])
        self.view_width = config["model"]["width"] // len(self.camera_order)
        self.backend = backend if backend is not None else self.backend_class(config)
        self.temporal = TemporalMetadata(
            config["model_fps"], config.get("latent_stride", 4)
        )

    @torch.inference_mode()
    def generate(self, sample):
        cfg = self.config
        model = cfg["model"]
        context = prepare_context(
            sample.images, self.camera_order, model["height"], self.view_width
        )
        result = self.backend.generate(
            context.to(model["device"], torch.bfloat16), sample.instruction
        )
        rgb, latent = result["rgb"], result["latents"]
        count = 1 + int(cfg["generation"]["num_output_frames"])
        slots = 1 + (count - 1) // self.temporal.latent_stride
        rgb = rgb[:, :count].float().cpu()
        frames = {}
        for index, name in enumerate(self.camera_order):
            start, end = index * self.view_width, (index + 1) * self.view_width
            tile = rgb[0, :, :, :, start:end].clamp(-1, 1).add(1).mul(127.5)
            frames[name] = [
                Image.fromarray(p.permute(1, 2, 0).byte().numpy()) for p in tile
            ]
            current = context[0, 0, :, :, start:end].add(1).mul(127.5)
            frames[name][0] = Image.fromarray(current.permute(1, 2, 0).byte().numpy())
        return FutureImageGenerationResult(
            frames,
            self.temporal,
            latent[:, :, :slots],
            self.layout,
            self.camera_order,
            {"generator": cfg.get("method", "vera")},
        )
