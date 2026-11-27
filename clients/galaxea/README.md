# Galaxea

Follow the [client setup](../README.md) and start your robot's ROS 2 drivers and
left/right IK controllers.

Before executing, complete [hand-eye calibration](../README.md#hand-eye-calibration)
for both wrists and set `calibration_file` to the JSON containing `wrist` and
`wrist_2`.

For the R1 Pro RelaxedIK setup:

```bash
ros2 launch mobiman r1_pro_left_arm_relaxed_ik_launch.py
ros2 launch mobiman r1_pro_right_arm_relaxed_ik_launch.py
```

Edit `config.yaml` with your feedback and command topics, camera feeds, wrist
calibrations and gripper units. The adapter uses `JointState` feedback and
`PoseStamped` tool poses. Pose feedback and target commands must share the IK
base frame (`torso_link4` for this setup). It does not perform TF conversion.
Use each gripper's control frame for its camera calibration.

```bash
python -m clients.common.client --config clients/galaxea/config.yaml \
  --prompt 'pick up the object' --infer-steps 4 --max-chunks 0 --execute
```

The client interpolates absolute tool targets. The external IK nodes produce
joint commands. Adapt the ROS interface if your driver uses different message
types. This camera policy leaves the mobile base stationary.
