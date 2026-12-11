<div align="center">

# Wrist Video Policy

### Wrist-Camera Video Diffusion as Generalizable Robot Policies

[Jingyuan Liu](https://jerryliujy.github.io/)<sup>1,2</sup>,
[Yongwei Chen](https://cyw-3d.github.io/)<sup>1,3</sup>, Yishan Yang<sup>1,4</sup>,
[Zexin He](https://github.com/ZexinHe)<sup>1,3</sup>, [Xingang Pan](https://xingangpan.github.io/)<sup>3,&#42;</sup>, [Zhi Hou](https://scholar.google.com/citations?user=vpjnH7AAAAAJ)<sup>1,&#42;</sup>

<sup>1</sup> ACE Robotics · <sup>2</sup> Fudan University<br>
<sup>3</sup> Nanyang Technological University · <sup>4</sup> Southeast University

<sup>*</sup> Corresponding authors

[Paper](https://arxiv.org/abs/2611.31079) ·
[Project Page](https://wrist-video-policy.github.io/) ·
[Video](https://wrist-video-policy.github.io/wvp-overview-web.mp4) ·
[Models](https://huggingface.co/liujingyuan/wrist-video-policy) ·
[Contact](mailto:jerryliujy@gmail.com)

</div>

This repository is actively being updated. If you have any questions, please open an issue.

**WVP turns video prediction into robot actions through wrist-camera motion.**
Model stitching connects video latents to a geometric pose estimator, predicting
wrist-camera trajectories and gripper opening. The robot client converts camera
motion into executable end-effector targets using hand-eye calibration.

![Wrist Video Policy teaser](assets/teaser.png)

We would greatly welcome contributions that bring more video models and robot
embodiments to WVP.

## Updates

- **2026-12-11** — Added DMD distillation for video models.

## Contents

- [Updates](#updates)
- [Supported video models](#supported-video-models)
- [Installation](#installation) and [model weights](#model-weights)
- [Inference](#inference)
  - [Distilled video inference](docs/dmd/models.md)
  - Robot clients: [Franka](clients/franka/README.md), [Piper](clients/piper/README.md), [Galaxea](clients/galaxea/README.md)
  - [Add a robot embodiment](#add-a-robot-embodiment)
- [Train a DMD model](#train-a-dmd-model)
- [Train Stitch](#train-stitch)
  - [Add a new video model](#add-a-new-video-model)
- [Acknowledgements](#acknowledgements), [citation](#citation) and [license](#license)

## Supported video models

Choose a [video generator and Stitch training config](docs/models.md#video-generators) for your experiment.

## Installation

```bash
git clone https://github.com/jerryliujy/wrist-video-policy.git
cd wrist-video-policy
```

Follow the [setup guide](docs/setup.md) for the environment and assets required by your chosen generator.

### Model weights

Download our [checkpoints from Hugging Face](https://huggingface.co/liujingyuan/wrist-video-policy) from the repository root:

```bash
hf download liujingyuan/wrist-video-policy --local-dir checkpoints
```

See the [checkpoint table](docs/models.md#model-weights) for individual downloads.

## Inference

Choose your robot and configure its cameras, server address and hand-eye calibration
using the linked client guide.

| Robot | Server configs | Client config |
| --- | --- | --- |
| [Franka](clients/franka/README.md) | `configs/envs/franka/` | `clients/franka/config.yaml` |
| [Piper](clients/piper/README.md) | `configs/envs/piper/` | `clients/piper/config.yaml` |
| [Galaxea](clients/galaxea/README.md) | `configs/envs/galaxea/` | `clients/galaxea/config.yaml` |

**Server** (model machine):

Choose a server config from the [setup guide](docs/setup.md#start-a-franka-server) and set `SERVER_CONFIG` to its path. Then start the server:

```bash
python -m world_to_pose.envs.server --config "$SERVER_CONFIG" --host 0.0.0.0 --port 8097
```

**Client** (robot machine):

Complete the robot's hardware setup and hand-eye calibration before executing.
For Franka, follow the [ManiMux setup](clients/franka/README.md#install-manimux).

```bash
python -m pip install -r clients/requirements.txt
python -m clients.common.client --config clients/franka/config.yaml \
  --prompt 'pick up the cube' --infer-steps 4 --translation-scale 1.0 \
  --gripper-mode binary --gripper-binary-threshold 0.9 --max-chunks 0 --execute
```

Omit `--execute` to preview. See [client configuration](clients/README.md) for control options.
Hand-eye conversion runs on the client.

Set `output.save_generation: true` to save real and generated images alongside
`actions.json`, organized by episode and request under `output.output_dir`.

### Add a robot embodiment

Register the robot in [embodiments.py](world_to_pose/envs/embodiments.py), add its
server and client configs, and implement the [hardware interfaces](clients/common/interfaces.py)
if your SDK is not already supported. See the [client guide](clients/README.md).

## Train a DMD model

Follow [Train a DMD model](docs/dmd/README.md#train-a-dmd-model) to prepare observations, distill a teacher into a few-step student and export its weights. To integrate another generator, implement the [training adapter](world_to_pose/generators/dmd/training/flow.py).

## Train Stitch

Stitch training requires only RGB video inputs, with supervision provided by the
frozen expert pose estimator. We welcome experiments with different datasets.

Set the expert checkpoint, VAE and dataset paths using the [training guide](docs/stitch.md).
Set `STITCH_TRAIN_CONFIG` to a recipe from the [model index](docs/models.md#video-generators), then probe a layer and train.

```bash
stitch-probe --config "$STITCH_TRAIN_CONFIG" --out-dir outputs/probe

torchrun --standalone --nproc_per_node=8 -m stitch.training.cli \
  --config "$STITCH_TRAIN_CONFIG" \
  --stitch-init outputs/probe/best_stitch.pt --output-dir outputs/stitch
```

Append `--resume` to continue training.

Export for inference:

```bash
stitch-export --checkpoint /path/to/model.pt \
  --training-config outputs/stitch/training_config.yaml --output weights/my_stitch
export STITCH_CHECKPOINT=$PWD/weights/my_stitch/model.pt
export STITCH_TRAINING_CONFIG=$PWD/weights/my_stitch/training_config.yaml
```

### Add a new video model

1. Define its latent space and image layout in a [generator adapter](world_to_pose/generators).
2. Train Stitch using our five-source mixture or your own dataset. Only RGB inputs are required.
3. Register the adapter and add an inference config pointing to your exported Stitch model.

See the [training guide](docs/stitch.md) for encoder and dataset integration.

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

## License

Our code is released under the [MIT License](LICENSE). Third-party components retain their original licenses.
