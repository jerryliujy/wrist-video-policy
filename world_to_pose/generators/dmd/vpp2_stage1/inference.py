"""Generate with an exported VPP2 DMD student and the same panel encoding as training."""

import torch

from ...vpp2 import VPP2Adapter, VPP2Backend
from .training import Vpp2Stage1Flow, encode_panel, compose_panel


class StudentBackend(VPP2Backend):
    @torch.inference_mode()
    def predict_latents(self, image, prompt, settings, size):
        dev = torch.device(self.cfg["device"])
        flow = Vpp2Stage1Flow(
            {"frames": settings.num_frames, "shift": settings.sigma_shift}
        )
        with self.lock, torch.random.fork_rng(devices=[dev]), torch.cuda.device(dev):
            self.preload()
            torch.cuda.manual_seed(settings.seed)
            c = encode_panel(self.model, image, prompt, negative=False)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                return flow.rollout(self.model.dit, c, settings.sampling_steps)


class Vpp2DMDAdapter(VPP2Adapter):
    def __init__(self, config):
        super().__init__(config, backend=StudentBackend(config), compose=compose_panel)
