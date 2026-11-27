# Runtime interface

Run the included [client](../clients/README.md) on the robot computer.
Camera names must match `real_robot.camera_map` in the server config.

The WebSocket connection uses msgpack NumPy encoding. The server sends metadata
on connection. A Franka request is:

```python
{
    "endpoint": "infer",
    "observation": {
        "images": {"cam_high": rgb_external, "cam_wrist": rgb_wrist},
        "state.joints": joints,  # seven radians
        "state.gripper_w": opening,  # 0 closed, 1 open
        "prompt": "pick up the cube",
    },
    "action_index": 0,
    "infer_steps": 4,
}
```

Franka VERA/Nano also receive `images.cam_high_2`. For dual-arm robots, send
both wrist images and one opening value per arm, ordered left then right.
Images are uint8 RGB.
Responses contain `actions` and `action_execution_fps`. Each wrist block is
`[dx, dy, dz, qx, qy, qz, qw, opening]`: adjacent camera-local motion in metres
and xyzw quaternion, plus absolute normalized gripper opening.
Franka sends one wrist block (8 values). Piper sends two (16 values). Galaxea
adds three stationary-base values (19 values). The client handles hand-eye
conversion, IK and execution.

Stitch uses the generator's configured latent time stride:

```yaml
generator:
  model_fps: 15.0
  latent_stride: 4
```

`latent_stride` defaults to 4 and can be overridden for another VAE. It controls
latent selection, corresponding RGB frame indices and the advertised action rate
(`model_fps / latent_stride`). RGB VGGT uses `pose_estimator.frame_stride` instead.
