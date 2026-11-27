"""Shared camera-motion wire protocol. Robot control stays client-side."""

import numpy as np
from PIL import Image

from ..sample_schema import PipelineSample

WIRE_METADATA = {
    "wire_action_pose_target": "camera",
    "action_semantics": "adjacent_camera_local_delta",
    "quaternion_order": "xyzw",
    "translation_unit": "metre",
    "gripper_convention": "normalized_opening",
}


def lookup(mapping, key):
    if key in mapping:
        return mapping[key]
    value = mapping
    for part in key.split("."):
        value = value[part]
    return value


def decode_array(value):
    """Accept decoded arrays and the Franka client's explicit ndarray envelope."""
    if isinstance(value, dict):
        fields = {
            key.decode() if isinstance(key, bytes) else key: item
            for key, item in value.items()
        }
        data, dtype = fields["data"], fields["dtype"]
        dtype = dtype.decode() if isinstance(dtype, bytes) else dtype
        array = (
            np.frombuffer(data, dtype=dtype)
            if isinstance(data, bytes)
            else np.asarray(data, dtype=dtype)
        )
        return array.reshape(fields["shape"])
    return np.asarray(value)


def observation_to_sample(observation, camera_map, *, episode_id="default"):
    images = {}
    for name, key in camera_map.items():
        pixels = decode_array(lookup(observation, key))
        if pixels.ndim == 3 and pixels.shape[0] == 3 and pixels.shape[-1] != 3:
            pixels = pixels.transpose(1, 2, 0)
        if pixels.dtype != np.uint8 or pixels.ndim != 3 or pixels.shape[-1] != 3:
            raise ValueError(f"{key} must be uint8 RGB, CHW or HWC")
        images[name] = Image.fromarray(pixels)
    opening = (
        decode_array(lookup(observation, "state.gripper_w"))
        .astype(np.float32)
        .reshape(-1)
    )
    if np.any((opening < 0) | (opening > 1)):
        raise ValueError("state.gripper_w must be normalized opening in [0,1]")
    instruction = observation["prompt"]
    if not instruction.strip():
        raise ValueError("prompt must contain the task instruction")
    state = observation.get("state", {})
    joints = observation.get("state.joints", state.get("joints"))
    return PipelineSample(
        images,
        instruction,
        opening,
        episode_id,
        joint_positions=None if joints is None else decode_array(joints),
    )


def format_response(result, metadata, request, *, chunk_index):
    start = int(request.get("action_index", 0))
    horizon = len(result.actions)
    end = min(horizon, start + int(request.get("infer_steps", horizon)))
    if not 0 <= start < end:
        raise ValueError("Requested action slice is outside the predicted horizon")
    return dict(
        metadata,
        actions=result.actions,
        action_execution_fps=result.action_fps,
        action_horizon=horizon,
        action_index=start,
        action_end=end,
        action_count=end - start,
        chunk_index=chunk_index,
    )
