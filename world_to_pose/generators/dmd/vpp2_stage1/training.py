"""VPP2 conditions the entire noisy clip on a separate image latent."""

from pathlib import Path

import numpy as np
import torch

from ....config import load_config
from ..training.flow import FlowAdapter, expand


def compose_panel(images):
    from vpp2.utils.conditioning import prepare_image

    views = [images["reference"], images.get("wrist"), images.get("wrist_2")]
    return prepare_image(views, "robot")[0]


def encode_panel(native, image, prompt, *, negative):
    dev = native.device
    rgb = (
        torch.from_numpy(np.array(image, copy=True))
        .permute(2, 0, 1)[None]
        .to(dev)
        .float()
        .div(127.5)
        .sub(1.0)
    )
    with torch.autocast("cuda", dtype=torch.bfloat16):
        positive, _ = native.encode_prompt([prompt])
        neg = native.encode_prompt([""])[0].bfloat16() if negative else None
    with torch.autocast("cuda", dtype=torch.float16):
        clip = native._encode_clip_fea_from_image(rgb)
    return dict(
        image=native._encode_input_image_latents_tensor(rgb),
        positive=positive.bfloat16(),
        negative=neg,
        clip=clip.bfloat16(),
    )


class Vpp2Stage1Flow(FlowAdapter):
    def block_types(self):
        from vpp2.models.wan21_14b.wan_video_dit import DiTBlock

        return {DiTBlock}

    def load_model(self, trainable):
        from vpp2.models.wan21_14b.helpers.loader import (
            _load_json_config,
            _load_state_into_model,
        )
        from vpp2.models.wan21_14b.wan_video_dit import (
            WanVideoDiT,
            precompute_freqs_cis_3d,
        )

        source = load_config(self.config["teacher_generator"])["generator"]
        arch = _load_json_config(Path(source["wan_model_dir"]))
        with torch.device("meta"):
            model = WanVideoDiT(
                **arch,
                video_attention_mask_mode="bidirectional",
                use_gradient_checkpointing=trainable,
            )
        _load_state_into_model(
            model,
            source["checkpoint_path"],
            torch.float32 if trainable else torch.bfloat16,
        )
        model.freqs = precompute_freqs_cis_3d(model.attn_head_dim)
        return model

    def make_encoder(self, device):
        from ...vpp2 import VPP2Backend

        source = load_config(self.config["teacher_generator"])["generator"]
        backend = VPP2Backend({**source, "device": str(device)})
        backend.preload()

        def encode(images, prompt):
            image = compose_panel(images)
            return encode_panel(backend.model, image, prompt, negative=True)

        return encode

    def noise(self, c):
        b, ch, _, h, w = c["image"].shape
        return torch.randn(
            b,
            ch,
            (self.config["frames"] - 1) // 4 + 1,
            h,
            w,
            device=c["image"].device,
            dtype=torch.float32,
        )

    def sigmas(self, steps, device):
        from vpp2.inference import sampling_timesteps

        t = sampling_timesteps(steps, self.config["shift"], device).float() / 1000
        return torch.cat([t, t.new_zeros(1)])

    def clean(self, model, x, sigma, c, *, guided=False):
        def predict(text):
            return model(
                x=x.to(c["image"].dtype),
                timestep=sigma * 1000,
                context=text,
                clip_fea=c["clip"],
                condition_latents=c["image"],
            ).float()

        v = predict(c["positive"])
        if guided:
            neg = predict(c["negative"])
            v = neg + self.config["guidance"] * (v - neg)
        return x.float() - expand(sigma, x) * v

    def export(self, state, step):
        return "video_model.pth", {"dit": state, "step": step}
