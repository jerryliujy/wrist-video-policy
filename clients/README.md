# Robot clients

On the robot computer, install the client dependencies with Python 3.10 or newer.
For ROS 2, use the Python interpreter supplied with your ROS installation:

```bash
python -m pip install -r clients/requirements.txt
```

Choose and edit `clients/franka/config.yaml`, `clients/piper/config.yaml`, or
`clients/galaxea/config.yaml`. Set the server URL, camera sources, robot interface,
and `calibration_file`. **Before executing, perform hand-eye calibration for each
wrist** and save the measured transforms in the JSON format below. Hand-eye
conversion runs only in the client. The server returns camera-local motion and
normalized gripper opening.

```bash
python -m clients.common.client --config clients/franka/config.yaml \
  --prompt 'pick up the cube' --infer-steps 4 --max-chunks 0 --execute
```

Replace the config for another robot. Omit `--execute` to plan without sending
motion. `--max-chunks 1` runs one chunk. The server supplies the model action rate.
Real input images and `actions.json` are saved in the configured output directory.
The action record contains camera actions, tool targets and planned execution commands.

## Hand-eye calibration

Set one JSON file in the client config:

```yaml
calibration_file: /path/to/hand_eye.json
```

The file is a dictionary keyed by wrist name. Each value is a 4×4
`tool_from_camera` matrix, mapping camera optical coordinates into the same tool
frame used by robot feedback and IK. Translation is in metres.
For the supplied Franka setup, this is the flange frame `link8`.

```json
{
  "wrist": [
    [1, 0, 0, 0.03],
    [0, 1, 0, 0.00],
    [0, 0, 1, 0.05],
    [0, 0, 0, 1]
  ],
  "wrist_2": [
    [1, 0, 0, -0.03],
    [0, 1, 0, 0.00],
    [0, 0, 1, 0.05],
    [0, 0, 0, 1]
  ]
}
```

Replace these example matrices with your measured calibration. Franka needs
`wrist` only. Piper and Galaxea need both `wrist` and `wrist_2`. The client reads
the file at startup and matches each transform by name, independent of JSON key
order. Match the keys to `arms` in the client config and the server wrist names.

## Inference controls

Set defaults in the client config. Command-line options override them:

```yaml
inference:
  infer_steps: null
  translation_scale: 1.0
  gripper_mode: continuous
  gripper_binary_threshold: 0.9
```

| Option | Behavior |
| --- | --- |
| `--infer-steps 4` | Execute up to four predicted actions, then observe and replan. `null` uses the server's `action_exec_steps`. This is not the diffusion step count. |
| `--translation-scale 1.0` | Multiply each wrist's camera-local xyz delta before hand-eye conversion. Rotation is unchanged. `--scale` is an alias. |
| `--gripper-mode continuous` | Preserve predicted opening. |
| `--gripper-mode binary` | Open when predicted opening is at least the threshold, otherwise close. |
| `--gripper-binary-threshold 0.9` | Set the binary decision threshold. `--gripper-threshold` is an alias. |

Gripper targets use `0=closed` and `1=open`. The server returns predicted opening.
Gripper mode and threshold are configured only on the client. Both wrists use
the same settings. Interpolated execution is preserved.

```bash
python -m clients.common.client --config clients/franka/config.yaml \
  --prompt 'pick up the cube' --infer-steps 4 --translation-scale 1.0 \
  --gripper-mode binary --gripper-binary-threshold 0.9 --max-chunks 0 --execute
```

The client's `actions.json` stores `raw_actions` from the server and `actions`
after these adjustments, together with the tool targets and planned commands.

| Robot | Interface | Control |
| --- | --- | --- |
| [Franka](franka/README.md) | ManiMux | Local IK and joint interpolation |
| [Piper](piper/README.md) | ROS 2 | Local IK and joint interpolation |
| [Galaxea](galaxea/README.md) | ROS 2 | Interpolated poses sent to external IK |

## Connect your interfaces

`robot.class` and `cameras.class` select Python classes. Their `args` entries are
passed to the constructor. Implement `Robot` or `Cameras` in `common/interfaces.py`
to use a different SDK. No server changes are needed.

- `Robot.read()` returns one `ArmState` per wrist: joints in radians, normalized
  opening (0 closed, 1 open), and the measured base-from-tool 4×4 transform.
- `Robot.send()` accepts one absolute target per wrist, followed by opening.
  Joint control uses joint angles. Cartesian control uses xyz and xyzw quaternion.
- `Cameras.read()` returns camera-name → native-resolution uint8 HWC RGB.
  Names must match the server's `real_robot.camera_map`.

The included HTTP camera adapter reads NPZ camera feeds. Configure the URL,
image field, timestamp field and RGB/BGR order for each camera. Replace it with
your camera SDK adapter if you do not run a capture service.

Both arms share each segment's duration. Joint control retains velocity-limited
interpolation. Calibration, robot drivers and collision handling belong to your
robot setup. This client does not plan around obstacles.
