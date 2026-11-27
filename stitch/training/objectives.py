"""Original VGGT iterative camera objective and current-opening gripper loss."""

import torch
import torch.nn.functional as F

from ..geometry.pose import mat_to_quat, pose_encoding_to_camera


def first_frame_w2c(encoding, cameras, times):
    camera_to_world = pose_encoding_to_camera(encoding.float()).reshape(
        -1, cameras, times, 4, 4
    )
    return torch.linalg.inv(camera_to_world) @ camera_to_world[:, :, :1]


def masked_mean(values, mask):
    # Only available wrists contribute to expert supervision.
    return values[mask].mean() if mask.any() else values.sum() * 0


class CameraObjective:
    def __init__(self, settings):
        self.gamma = settings["gamma"]

    def __call__(self, stages, target, valid):
        target = target.detach().float()
        _, cameras, times = target.shape[:3]
        target_q = mat_to_quat(target[..., :3, :3])
        translation = target.new_zeros(())
        rotation = target.new_zeros(())
        for index, stage in enumerate(stages):
            matrix = first_frame_w2c(stage, cameras, times)
            xyz, quaternion = matrix[..., :3, 3], mat_to_quat(matrix[..., :3, :3])
            weight = self.gamma ** (len(stages) - index - 1) / len(stages)
            translation = translation + weight * masked_mean(
                (xyz - target[..., :3, 3]).abs().clamp(max=100), valid
            )
            rotation = rotation + weight * masked_mean(
                (quaternion - target_q).abs(), valid
            )
        return translation, rotation


class StitchObjective:
    def __init__(self, settings, gripper_activation, expert):
        self.settings = settings
        self.camera = CameraObjective(settings)
        self.gripper_activation = gripper_activation
        self.expert = expert

    def __call__(self, output, batch):
        target, valid, grip, grip_valid = self.expert(batch)
        translation, rotation = self.camera(output["pose_enc_list"], target, valid)
        logits = output["gripper_logits"].float()
        prediction = (
            logits.sigmoid() if self.gripper_activation == "sigmoid" else logits
        )
        if self.settings["gripper_loss"] == "bce":
            gripper = masked_mean(
                F.binary_cross_entropy_with_logits(logits, grip, reduction="none"),
                grip_valid,
            )
        else:
            gripper = masked_mean(
                F.smooth_l1_loss(prediction, grip, reduction="none"), grip_valid
            )
        loss = (
            self.settings["camera_weight"] * (translation + rotation)
            + self.settings["gripper_weight"] * gripper
        )
        return loss, {
            "loss": loss.detach(),
            "translation_l1": translation.detach(),
            "quaternion_l1": rotation.detach(),
            "gripper_loss": gripper.detach(),
        }
