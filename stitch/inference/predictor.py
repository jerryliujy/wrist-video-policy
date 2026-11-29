"""Public Stitch inference independent of the policy runtime and generator."""

import torch

from ..checkpoints.weights import load_weights
from ..geometry import pose_encoding_to_camera
from ..models import StitchConfig, StitchModel
from ..training.config import load_config, readout_settings

CAMERA_SLOTS = {"reference": 0, "reference_2": 0, "wrist": 1, "wrist_2": 2}


class StitchPredictor:
    def __init__(self, model, *, device="cuda"):
        self.model = model.eval().requires_grad_(False).to(device)
        self.device = torch.device(device)

    @classmethod
    def from_checkpoint(cls, checkpoint, training_config, *, device="cuda"):
        settings = readout_settings(load_config(training_config))
        model = StitchModel(StitchConfig(**settings))
        load_weights(model, checkpoint)
        return cls(model, device=device)

    @torch.inference_mode()
    def predict_latents(self, latents, *, camera_order, selected_cameras, layout):
        z = layout.camera_major(latents.to(self.device), camera_order, selected_cameras)
        batch, times, cameras = z.shape[0], latents.shape[2], len(selected_cameras)
        with torch.autocast(
            self.device.type, dtype=torch.bfloat16, enabled=self.device.type == "cuda"
        ):
            encoding, logits = self.model(
                z,
                camera_slots=[CAMERA_SLOTS[c] for c in selected_cameras],
                num_times=times,
            )
        poses = pose_encoding_to_camera(encoding.float()).reshape(
            batch, cameras, times, 4, 4
        )
        poses = torch.linalg.inv(poses[:, :, :1]) @ poses
        activation = self.model.config.gripper_activation
        if activation == "sigmoid":
            openings = logits.float().sigmoid()
        elif activation == "identity":
            openings = logits.float().clamp(0, 1)
        else:
            raise ValueError(f"Unknown gripper activation: {activation}")
        return poses.cpu().numpy(), openings.cpu().numpy()
