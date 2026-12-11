"""VPP2 video sampling and RobotPanels adaptation for one or two wrists."""

import copy
from dataclasses import dataclass
import logging
import os
from pathlib import Path
from threading import RLock
import time
from types import SimpleNamespace

import torch

from stitch.data.transforms.layouts import VPP2Layout

from ..sample_schema import FutureImageGenerationResult, TemporalMetadata

LOG = logging.getLogger(__name__)


@dataclass(frozen=True)
class VideoSettings:
    num_frames: int = 49
    num_output_frames: int = 32
    sampling_steps: int = 30
    guidance_scale: float = 4.0
    sigma_shift: float = 3.0
    negative_prompt: str = ""
    seed: int = 3402
    output_stride: int = 1


class LatentOutputModel:
    """Use the upstream sampler unchanged, replacing only its final RGB decoder."""

    def __init__(self, model):
        self.model = model

    def __getattr__(self, name):
        return getattr(self.model, name)

    def _decode_latents(self, latents):
        return latents


class VPP2Backend:
    """Own and preload a single upstream model; no subprocess or per-call reload."""

    def __init__(self, cfg):
        self.cfg = copy.deepcopy(cfg)
        self.model = None
        self.lock = RLock()

    def preload(self):
        with self.lock:
            if self.model is not None:
                return
            checkpoint = Path(self.cfg["checkpoint_path"]).expanduser()
            assets = Path(self.cfg["wan_model_dir"]).expanduser()
            os.environ.setdefault("VPP2_TORCH_LOAD_MMAP", "1")
            from vpp2.inference import DIT_OVERRIDES
            from vpp2.models.wan21_14b.wan21 import Wan21VideoModel

            device = torch.device(self.cfg.get("device", "cuda:0"))
            dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}[
                self.cfg.get("dtype", "bf16")
            ]
            torch.cuda.set_device(device)
            started = time.perf_counter()
            self.model = (
                Wan21VideoModel.from_wan21_14b_pretrained(
                    device=str(device),
                    torch_dtype=dtype,
                    model_id=str(assets),
                    dit_checkpoint_path=str(checkpoint),
                    tokenizer_max_len=512,
                    tokenizer_model_id=str(assets / "google/umt5-xxl"),
                    video_dit_config=DIT_OVERRIDES,
                    load_text_encoder=True,
                    load_clip_encoder=True,
                    video_scheduler=dict(
                        train_shift=3.0,
                        infer_shift=3.0,
                        num_train_timesteps=1000,
                        train_sampling_strategy="shifted_uniform",
                        beta_alpha=7.0,
                        beta_beta=1.0,
                    ),
                )
                .eval()
                .requires_grad_(False)
            )
            LOG.info(
                "VPP2 ready: checkpoint=%s load_seconds=%.2f",
                checkpoint,
                time.perf_counter() - started,
            )

    def predict_latents(self, image, prompt, settings, size):
        with self.lock:
            self.preload()
            from vpp2.inference import predict_video

            args = SimpleNamespace(
                **settings.__dict__,
                height=size[1],
                width=size[0],
                max_area=size[0] * size[1],
            )
            return predict_video(
                LatentOutputModel(self.model), image, prompt, args, settings.seed
            )

    def decode_latents(self, latents):
        """Decode generated latents for video artifacts, not pose inference."""
        with self.lock:
            return self.model._decode_latents(latents)


class VPP2Adapter:
    @staticmethod
    def image_layout():
        return VPP2Layout()

    def __init__(self, config, *, backend=None, compose=None):
        self.config = config
        self.layout = self.image_layout()
        self.camera_order = tuple(config["camera_order"])
        self.settings = VideoSettings(**config["generation"])
        self.backend = backend if backend is not None else VPP2Backend(config)
        self.compose = compose if compose is not None else self.layout.compose
        if backend is None:
            self.backend.preload()
        self.temporal = TemporalMetadata(
            config["model_fps"], config.get("latent_stride", 4)
        )

    @torch.inference_mode()
    def generate(self, sample):
        image = self.compose(sample.images)
        latent = self.backend.predict_latents(
            image, sample.instruction, self.settings, self.layout.output_hw[::-1]
        )
        count = 1 + self.settings.num_output_frames
        slots = 1 + self.settings.num_output_frames // self.temporal.latent_stride
        latent = latent[:, :, :slots]
        frames = self.backend.decode_latents(latent)[:count]
        views = [self.layout.split(frame) for frame in frames]
        views[0] = self.layout.split(image)
        return FutureImageGenerationResult(
            {name: [view[name] for view in views] for name in self.camera_order},
            self.temporal,
            latent,
            self.layout,
            self.camera_order,
            {"generator": self.config.get("method", "vpp2")},
        )
