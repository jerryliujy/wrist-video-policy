"""One explicit contract for RGB generation, latent readout and robot formatting."""

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from PIL import Image


@dataclass(frozen=True)
class TemporalMetadata:
    model_fps: float
    latent_stride: int = 4


@dataclass
class PipelineSample:
    """Synchronized current RGB views. Opening is normalized: 0 closed, 1 open."""

    images: dict[str, Image.Image]
    instruction: str
    gripper_opening: np.ndarray
    episode_id: str = "default"
    current_index: int = 0
    joint_positions: np.ndarray | None = None


@dataclass
class FutureImageGenerationResult:
    """Every stream includes frame zero, the condition frame.

    Latents include the condition slot and are carried by this result, never
    stored in image metadata or in a global adapter cache.
    """

    frames: dict[str, list[Image.Image]]
    temporal: TemporalMetadata
    latents: Any = None  # torch.Tensor [B,Z,T,H,W]; torch is an optional dependency.
    latent_layout: Any = None  # Policy-owned image/latent transform.
    camera_order: tuple[str, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def frame_count(self) -> int:
        return len(self.frames["wrist"])


@dataclass
class SamplePoseOutput:
    """Camera-to-world poses [T,A,4,4] in each wrist trajectory's reconstruction frame.

    frame_indices identify the corresponding RGB frames, including the current
    frame. Opening predictions have the same T entries.
    """

    camera_poses: np.ndarray
    frame_indices: list[int]
    gripper_openings: np.ndarray  # [T,A], same wrist order as camera_poses.
    camera_names: tuple[str, ...]


@dataclass
class PolicyOutput:
    actions: np.ndarray  # [T-1,8*A]: one xyz/xyzw/opening block per wrist.
    action_fps: float
    video: FutureImageGenerationResult
    poses: SamplePoseOutput
