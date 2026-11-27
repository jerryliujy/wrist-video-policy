# Piper

Follow the [client setup](../README.md) and source your ROS 2 driver environment.
Edit `config.yaml` with your left/right joint names, feedback and command topics,
URDFs, wrist calibrations and camera feeds.

The included adapter expects `JointState` for joint/gripper feedback and commands,
and `PoseStamped` for measured tool poses. Angles are radians. Tool pose feedback
must use the same base and control frame as the configured URDF IK.
Set `gripper_closed`/`gripper_open` to your driver's physical feedback/command units.
The topic names in the template are interface examples. Map them to your driver.

Before executing, complete [hand-eye calibration](../README.md#hand-eye-calibration)
for both wrists and set `calibration_file` to the JSON containing `wrist` and
`wrist_2`.

```bash
python -m clients.common.client --config clients/piper/config.yaml \
  --prompt 'stack the bowls' --infer-steps 4 --max-chunks 0 --execute
```

Left and right wrists map to `wrist` and `wrist_2`. Adapt `RosJointRobot` if your
Piper SDK or driver uses different ROS message types. Both arms are solved before
execution and their joint trajectories are interpolated together.
