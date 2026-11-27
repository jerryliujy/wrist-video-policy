# Franka

The client uses [ManiMux](https://github.com/SII-LiuLab/manimux) for Franka FR3
and Robotiq hardware access. WVP supplies camera-motion conversion, IK and
interpolated joint targets.

## Install ManiMux

On the robot computer, use Linux x86_64 and Python 3.12. From the WVP repository:

```bash
conda create -n wrist-client python=3.12 -y
conda activate wrist-client
mkdir -p third_party
git clone https://github.com/SII-LiuLab/manimux.git third_party/manimux
python -m pip install -e './third_party/manimux[franka,robotiq]' \
  -r third_party/manimux/scripts/setup/franka-linux-cp312.txt \
  -r clients/requirements.txt
```

The upstream SDK profile uses a Franky build with libfranka 0.19.0. Match the
SDK to your controller firmware using the
[ManiMux Franka guide](https://github.com/SII-LiuLab/manimux/blob/main/manimux/embodiments/arm/franka/README.md).
The ordinary PyPI Franky build does not provide the required tracking API.

## Configure the robot

Edit [config.yaml](config.yaml):

| Field | Value |
| --- | --- |
| `server.url` | `ws://MODEL_SERVER_IP:8097` |
| `robot.args.robot_model` | Absolute path to `third_party/manimux/manimux/configs/embodiment/robot/franka_fr3_robotiq.yaml` |
| `robot.args.hardware.arm.ip` | Franka controller IP |
| `robot.args.hardware.gripper.port` | Robotiq serial device |
| `robot.args.hardware.gripper.raw_open`, `raw_closed` | Measured gripper travel endpoints |
| `arms.wrist.ik.urdf_path` | Absolute path to `third_party/manimux/manimux/embodiments/arm/franka/assets/fr3v2_1.urdf` |
| `arms.wrist.ik.tool_frame` | `link8` for the FR3 flange |
| `calibration_file` | Path to the hand-eye JSON with a measured flange-from-camera matrix under `wrist` |
| `cameras.args.sources` | Camera feed URLs, image fields and color order |

The supplied model and URDF describe FR3. Use the corresponding model for your
robot. Enable FCI on the controller before connecting.

VERA and Nano use one wrist camera and two external cameras. VPP2 uses one wrist
and one external camera, so remove `cam_high_2` from that client configuration.
For a different camera SDK, follow [Connect your interfaces](../README.md#connect-your-interfaces).

Before executing, complete [hand-eye calibration](../README.md#hand-eye-calibration)
and set `calibration_file` to your measured transforms.

## Run

Start the WVP server on the model computer, then run from the WVP repository on
the robot computer:

```bash
python -m clients.common.client --config clients/franka/config.yaml \
  --prompt 'pick up the cube' --infer-steps 4 --translation-scale 1.0 \
  --gripper-mode binary --gripper-binary-threshold 0.9 --max-chunks 0 --execute
```

Omit `--execute` to preview. The [inference controls](../README.md#inference-controls)
also work for Piper and Galaxea. This client calls the ManiMux hardware API
directly, so a separate ManiMux session or RoboGUI process is not needed.

The adapter removes Franka's configured EE tool offset before applying the
flange-camera calibration. Hand-eye conversion and interpolation stay on the client.
