"""DROID conditions, per-slot RF labels and the native VERA checkpoint layout."""

import torch
from omegaconf import OmegaConf

from ....config import load_config
from ..training.flow import FlowAdapter, expand
from .sampling import sigma_grid, velocity


class VeraDroidFlow(FlowAdapter):
    def __init__(self, config):
        super().__init__(config)
        self.source = load_config(config["teacher_generator"])["generator"]
        self.algorithm = OmegaConf.load(self.source["model_config_path"])
        self.algorithm.model.tuned_ckpt_path = self.source["checkpoint_path"]
        from vera.video_model.algorithms.wan.utils.fm_solvers_unipc import (
            FlowUniPCMultistepScheduler,
        )

        solver = FlowUniPCMultistepScheduler(
            num_train_timesteps=self.algorithm.num_train_timesteps,
            shift=self.algorithm.sample_shift,
            use_dynamic_shifting=False,
        )
        solver.set_timesteps(config["teacher_steps"], shift=self.algorithm.sample_shift)
        self.no_history_time = solver.timesteps[0].item()

    def block_types(self):
        from vera.video_model.algorithms.wan.modules.model import WanAttentionBlock

        return {WanAttentionBlock}

    def load_model(self, trainable):
        from vera.video_model.algorithms.wan.modules.model import WanModel, rope_params
        from vera.video_model.algorithms.wan.wan_i2v import WanImageToVideo

        cfg = self.algorithm.model
        with torch.device("meta"):
            model = WanModel.from_config(
                WanModel._dict_from_json_file(cfg.ckpt_path + "/config.json")
            )
        model.load_state_dict(
            WanImageToVideo(self.algorithm)._load_tuned_state_dict(), assign=True
        )
        d = cfg.dim // cfg.num_heads
        model.freqs = torch.cat(
            [
                rope_params(1024, n)
                for n in (d - 4 * (d // 6), 2 * (d // 6), 2 * (d // 6))
            ],
            1,
        )
        if trainable:
            model.gradient_checkpointing_enable(p=1.0)
            return model.float()
        return model

    def make_encoder(self, device):
        from ...vera import VERABackend, prepare_context

        spec = self.source["model"]
        spec["device"] = str(device)
        a = VERABackend(self.source).pipeline._model
        views = spec["view_layout"]

        def encode(images, prompt):
            rgb = prepare_context(
                images, views, spec["height"], spec["width"] // len(views)
            ).to(device, torch.bfloat16)
            return dict(
                image=a.encode_video(rgb.transpose(1, 2)),
                positive=a.encode_text([prompt]),
                negative=a.encode_text([a.neg_prompt]),
                clip=a.clip_features(rgb),
            )

        return encode

    def noise(self, c):
        b, ch, _, h, w = c["image"].shape
        return (
            c["image"]
            .new_empty(b, ch, self.algorithm.diffusion_forcing.M, h, w)
            .normal_()
            .float()
        )

    def sigmas(self, steps, device):
        return sigma_grid(steps, self.algorithm.sample_shift, device)

    def clean(self, model, x, sigma, c, *, guided=False):
        hist = c["image"]
        b, _, k, _, _ = hist.shape
        total = k + x.shape[2]
        time = (
            sigma[:, None].expand(b, total).clone() * self.algorithm.num_train_timesteps
        )
        time[:, :k] = 0

        def predict(context, text, labels):
            return velocity(
                model,
                context,
                x,
                labels,
                text,
                c["clip"],
                self.algorithm.model.patch_size,
            )

        v = predict(hist, c["positive"], time)
        if guided:
            lang, history = self.algorithm.lang_guidance, self.algorithm.hist_guidance
            no_lang = predict(hist, c["negative"], time)
            time_hist = time.clone()
            time_hist[:, :k] = self.no_history_time
            no_hist = predict(torch.randn_like(hist), c["positive"], time_hist)
            v = (1 + lang + history) * v - lang * no_lang - history * no_hist
        return x.float() - expand(sigma, x) * v.float()

    def export(self, state, step):
        return "video_model.ckpt", {
            "state_dict": {"model." + k: v for k, v in state.items()},
            "step": step,
        }
