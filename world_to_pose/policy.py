"""Shared video → camera pose → action path for all model combinations."""

import numpy as np
from scipy.spatial.transform import Rotation

from .interfaces import VideoGenerator, PoseEstimator
from .sample_schema import PipelineSample, PolicyOutput


class VideoPosePolicy:
    def __init__(self, generator: VideoGenerator, estimator: PoseEstimator):
        self.generator = generator
        self.estimator = estimator

    @property
    def action_fps(self):
        temporal = self.generator.temporal
        return temporal.model_fps / self.estimator.frame_stride(temporal)

    def predict(self, sample: PipelineSample) -> PolicyOutput:
        video = self.generator.generate(sample)
        poses = self.estimator.estimate(video)
        matrices = np.asarray(poses.camera_poses, dtype=np.float64)
        steps = np.diff(poses.frame_indices)
        delta = np.linalg.inv(matrices[:-1]) @ matrices[1:]
        opening = np.asarray(poses.gripper_openings)[1:]
        opening = np.clip(opening, 0, 1)
        quaternion = Rotation.from_matrix(
            delta[..., :3, :3].reshape(-1, 3, 3)
        ).as_quat()
        quaternion = quaternion.reshape(*delta.shape[:2], 4)
        actions = (
            np.concatenate((delta[..., :3, 3], quaternion, opening[..., None]), axis=-1)
            .reshape(len(delta), -1)
            .astype(np.float32)
        )
        return PolicyOutput(actions, video.temporal.model_fps / steps[0], video, poses)
