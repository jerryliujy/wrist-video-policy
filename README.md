<div align="center">

# Wrist Video Policy

### Wrist-Camera Video Diffusion as Generalizable Robot Policies

[Jingyuan Liu](https://jerryliujy.github.io/)<sup>1,2</sup>,
Yongwei Chen<sup>1,3</sup>, Yishan Yang<sup>1,4</sup>,
Zexin He<sup>1,3</sup>, Xingang Pan<sup>3,&#42;</sup>, Zhi Hou<sup>1,&#42;</sup>

<sup>1</sup> ACE Robotics · <sup>2</sup> Fudan University<br>
<sup>3</sup> Nanyang Technological University · <sup>4</sup> Southeast University

<sup>*</sup> Corresponding authors

[Paper](https://arxiv.org/abs/2611.31079) ·
[Project Page](https://wrist-video-policy.github.io/) ·
[Video](https://wrist-video-policy.github.io/wvp-overview-web.mp4) ·
[Contact](mailto:jerryliujy@gmail.com)

</div>

This repository is actively being updated. If you have any questions, please open an issue.

**WVP turns video prediction into robot actions through wrist-camera motion.**
Model stitching connects video latents to a geometric pose estimator, predicting
wrist-camera trajectories and gripper opening. The robot client converts camera
motion into executable end-effector targets using hand-eye calibration.

![Wrist Video Policy teaser](assets/teaser.png)

This repository provides inference and Stitch training with VERA, VPP2 and
Cosmos3 Nano-DROID video backbones.
We would greatly welcome contributions that bring more video models and robot
embodiments to WVP.

## Inference

[Install dependencies and download weights](docs/setup.md), then run from the
repository root. Set `STITCH_CHECKPOINT` and `STITCH_ARCHITECTURE` to your exported readout.

| Robot | Server config directory | Client config |
| --- | --- | --- |
| [Franka](clients/franka/README.md) | `configs/envs/franka/` | `clients/franka/config.yaml` |
| [Piper](clients/piper/README.md) | `configs/envs/piper/` | `clients/piper/config.yaml` |
| [Galaxea](clients/galaxea/README.md) | `configs/envs/galaxea/` | `clients/galaxea/config.yaml` |

Choose `vera_stitch.yaml` or `vpp2_stitch.yaml` in the server directory.
Franka also supports `cosmos3_nano_stitch.yaml` with the separate Nano environment.
Config names follow `<video_model>_<pose_estimator>.yaml` for every robot.
Each config directly composes `generator`, `pose_estimator`, `real_robot` and
`output` settings. RGB variants are `vera_vggt.yaml` and `vpp2_vggt.yaml`.
Set camera names in that directory's `base.yaml`. Configure the server URL,
robot/camera interfaces and hand-eye calibration in the client config.
See [client setup](clients/README.md) for the interface fields.

**Server** (model machine):

RGB VGGT and Stitch use the same server, [world_to_pose/envs/server.py](world_to_pose/envs/server.py).
The config selects the generator and pose estimator.

| Franka policy | Config | Environment |
| --- | --- | --- |
| VERA + VGGT | `configs/envs/franka/vera_vggt.yaml` | `wrist-video-policy` |
| VERA + Stitch | `configs/envs/franka/vera_stitch.yaml` | `wrist-video-policy` |
| Cosmos3 Nano + Stitch | `configs/envs/franka/cosmos3_nano_stitch.yaml` | Cosmos-Framework `.venv` |

```bash
python -m world_to_pose.envs.server \
  --config configs/envs/franka/vera_stitch.yaml --host 0.0.0.0 --port 8097
```

**Client** (robot machine):

For Franka, first complete the [ManiMux setup](clients/franka/README.md#install-manimux).
Before executing, perform hand-eye calibration for each wrist and set the client
`calibration_file` to your [calibration JSON](clients/README.md#hand-eye-calibration).

```bash
python -m pip install -r clients/requirements.txt
python -m clients.common.client --config clients/franka/config.yaml \
  --prompt 'pick up the cube' --infer-steps 4 --translation-scale 1.0 \
  --gripper-mode binary --gripper-binary-threshold 0.9 --max-chunks 0 --execute
```

Replace the config paths using the table. Omit `--execute` to preview.
Set defaults in the client config under `inference`. Command-line options override them.
`--infer-steps` selects actions per chunk. `--translation-scale` scales camera
translation before hand-eye conversion. Gripper mode is `continuous` or `binary`,
with `0=closed` and `1=open`. Gripper mode and threshold are configured only on
the client.
The server returns camera motion and gripper opening. Hand-eye conversion,
IK and interpolation run on the client.

Set `output.output_dir` and `output.save_generation: true` in the server config.
Each inference saves real inputs under `server_*/request_*/real/` and generated
images under `server_*/request_*/generated/<camera>/`, plus predicted actions and
frequency in `actions.npz`. The client saves real inputs and `actions.npz` under
its `output_dir`, including camera actions, converted tool targets and planned
execution commands.

### Add a robot embodiment

1. Register its wrist order and action layout in [embodiments.py](world_to_pose/envs/embodiments.py).
2. Add `configs/envs/<robot>/` with the embodiment name, camera mapping and model settings. Match the generator views and estimator wrist order.
3. Add `clients/<robot>/config.yaml` with hardware interfaces, control mode, IK/trajectory settings and the calibration JSON path. Reuse an existing adapter or implement [Robot and Cameras](clients/common/interfaces.py) for your SDK.

Use the shared server and client commands above with the new configs. Hand-eye
conversion stays on the client.

## Train Stitch

Stitch training requires only RGB video inputs, with supervision provided by the
frozen expert VGGT. We welcome experiments with different datasets.

Fill in `paths.expert_checkpoint`, `encoder.checkpoint`, and `data.root` in
`stitch/configs/train/base.yaml`. Configure dataset paths and the validation
manifest as described in [training setup](docs/stitch.md).

```bash
stitch-probe --config stitch/configs/train/vpp2_expert.yaml --out-dir outputs/probe_vpp2

torchrun --standalone --nproc_per_node=8 -m stitch.training.cli \
  --config stitch/configs/train/vpp2_expert.yaml \
  --stitch-init outputs/probe_vpp2/best_stitch.pt --output-dir outputs/vpp2
```

For VERA, use `vera_expert.yaml`. For Nano, use `cosmos3_nano_expert.yaml`.
Use separate output directories. Append `--resume` to continue training.

Export for inference:

```bash
stitch-export --checkpoint /path/to/model.pt \
  --training-config outputs/vpp2/training_config.yaml --output weights/my_stitch
export STITCH_CHECKPOINT=$PWD/weights/my_stitch/model.pt
export STITCH_ARCHITECTURE=$PWD/weights/my_stitch/architecture.yaml
```

## Acknowledgements

We thank the authors and contributors of the projects that make this work possible:

- [VGGT](https://github.com/facebookresearch/vggt) provides the geometric backbone for our pose estimator.
- [VERA](https://github.com/sizhe-li/VERA), [VPP2](https://github.com/roboterax/video-prediction-policy-2), [Wan2.1](https://github.com/Wan-Video/Wan2.1), [Wan2.2](https://github.com/Wan-Video/Wan2.2) and [Cosmos-Framework](https://github.com/NVIDIA/cosmos-framework) provide video models and inference implementations.
- [Diffusers](https://github.com/huggingface/diffusers) provides video VAE components.
- [ManiMux](https://github.com/SII-LiuLab/manimux), [Franky](https://github.com/TimSchneider42/franky) and its [tracking build](https://github.com/Brunch-Life/franky), [libfranka](https://github.com/frankarobotics/libfranka) and [Pinocchio](https://github.com/stack-of-tasks/pinocchio) support robot control and kinematics.

## Citation

If you find this work useful, please cite:

```bibtex
@article{liu2026wrist,
  title   = {Wrist-Camera Video Diffusion as Generalizable Robot Policies},
  author  = {Liu, Jingyuan and Chen, Yongwei and Yang, Yishan and He, Zexin and Pan, Xingang and Hou, Zhi},
  journal = {arXiv preprint arXiv:2611.31079},
  year    = {2026},
  url     = {https://arxiv.org/abs/2611.31079}
}
```
