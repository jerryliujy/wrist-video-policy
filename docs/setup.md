# Setup

On the model server: Linux x86_64, an NVIDIA GPU with a CUDA 12.8-compatible driver,
and Conda.

## Get the code

```bash
git clone https://github.com/jerryliujy/wrist-video-policy.git
cd wrist-video-policy
mkdir -p third_party
git clone https://github.com/facebookresearch/vggt.git third_party/vggt
```

## VERA and VPP2 environment

Run from the repository root:

```bash
unset PYTHONPATH PYTHONHOME
export PYTHONNOUSERSITE=1
conda env create -f environment.yaml
conda activate wrist-video-policy
export USE_TF=0
git clone https://github.com/roboterax/video-prediction-policy-2.git third_party/vpp2
git clone https://github.com/sizhe-li/VERA.git third_party/VERA
python -m pip install --no-deps -e third_party/vggt -e third_party/vpp2 -e third_party/VERA -e .
```

Keep `--no-deps` when installing the upstream packages to preserve the versions
in `requirements.txt`. VERA's package metadata pins a different Torch stack.

Cosmos Nano uses the separate environment below. Robot computers only need the
[client dependencies and their hardware drivers](../clients/README.md).

## Download weights

### VERA-Omni

```bash
hf download sizhe-lester-li/VERA --include 'omni-wan/*' --local-dir weights/vera
hf download Wan-AI/Wan2.1-I2V-14B-480P --local-dir weights/wan21 \
  --include 'Wan2.1_VAE.pth' 'models_t5_umt5-xxl-enc-bf16.pth' \
            'models_clip_open-clip-xlm-roberta-large-vit-huge-14.pth' 'google/**' 'xlm-roberta-large/**'
export VERA_CHECKPOINT=$PWD/weights/vera/omni-wan/video_model.dit_bf16.ckpt
export VERA_WAN14B_CKPT_ROOT=$PWD/weights/wan21
```

### VERA-DROID (Franka)

```bash
hf download sizhe-lester-li/VERA --include 'wan-droid-14b/*' --local-dir weights/vera
export VERA_DROID_CKPT_DIR=$PWD/weights/vera/wan-droid-14b
```

Use the same `VERA_WAN14B_CKPT_ROOT` download above. Select
`configs/envs/franka/vera_vggt.yaml` or `vera_stitch.yaml`.
These use the bundled [DROID algorithm config](../configs/generators/vera/droid.yaml)
with two external views and one wrist view.

### VPP2 Stage-1

```bash
hf download Haodong082399/VPP2 --local-dir weights/vpp2 \
  --include 'config.json' 'checkpoints_video/vpp2-video-stage1-49f.pth' \
            'checkpoints/Wan2.1-I2V-14B-480P/**'
export VPP2_CHECKPOINT=$PWD/weights/vpp2/checkpoints_video/vpp2-video-stage1-49f.pth
export WAN_MODEL_DIR=$PWD/weights/vpp2/checkpoints/Wan2.1-I2V-14B-480P
```

### WVP checkpoints

Download the checkpoints from [Hugging Face](https://huggingface.co/liujingyuan/wrist-video-policy):

```bash
hf download liujingyuan/wrist-video-policy --local-dir checkpoints
```

Checkpoint paths:

| Model | Checkpoint |
| --- | --- |
| Expert VGGT | `checkpoints/vggt_expert.pt` |
| VERA Stitch | `checkpoints/stitch/vera_stitch.pt` |
| VPP2 Stitch | `checkpoints/stitch/vpp2_stitch.pt` |
| Cosmos3 Nano Stitch | `checkpoints/stitch/cosmos3_nano_stitch.pt` |

## Cosmos3 Nano-DROID environment

After **Get the code**, use the official Cosmos-Framework environment for Nano.
The VERA/VPP2 Conda environment is not required:

```bash
unset PYTHONPATH PYTHONHOME
export PYTHONNOUSERSITE=1 USE_TF=0
export WRIST_POLICY_ROOT=$PWD
python -m pip install uv==0.11.29
git clone https://github.com/NVIDIA/cosmos-framework.git third_party/cosmos-framework
cd third_party/cosmos-framework
uv sync --python 3.13 --all-extras --group cu128 --group policy-server
source .venv/bin/activate
cd "$WRIST_POLICY_ROOT"
uv pip install --python "$VIRTUAL_ENV/bin/python" -r requirements-cosmos3.txt
uv pip install --python "$VIRTUAL_ENV/bin/python" --no-deps -e third_party/vggt -e .
hf download nvidia/Cosmos3-Nano-Policy-DROID --local-dir weights/cosmos3-nano-droid
export COSMOS3_NANO_CHECKPOINT=$PWD/weights/cosmos3-nano-droid
```

Set the matching Stitch checkpoint paths, then use `wrist-serve --config configs/envs/franka/cosmos3_nano_stitch.yaml`.


## Start a Franka server

Run the block for your model from the repository root.

### VERA-DROID + Stitch

```bash
conda activate wrist-video-policy
export USE_TF=0
export VERA_DROID_CKPT_DIR=$PWD/weights/vera/wan-droid-14b
export VERA_WAN14B_CKPT_ROOT=$PWD/weights/wan21
export STITCH_CHECKPOINT=$PWD/checkpoints/stitch/vera_stitch.pt
export STITCH_TRAINING_CONFIG=$PWD/configs/stitch/train/vera_expert.yaml
CUDA_VISIBLE_DEVICES=0 wrist-serve \
  --config configs/envs/franka/vera_stitch.yaml --host 0.0.0.0 --port 8097
```

### VPP2 Stage-1 + Stitch

```bash
conda activate wrist-video-policy
export USE_TF=0
export VPP2_CHECKPOINT=$PWD/weights/vpp2/checkpoints_video/vpp2-video-stage1-49f.pth
export WAN_MODEL_DIR=$PWD/weights/vpp2/checkpoints/Wan2.1-I2V-14B-480P
export STITCH_CHECKPOINT=$PWD/checkpoints/stitch/vpp2_stitch.pt
export STITCH_TRAINING_CONFIG=$PWD/configs/stitch/train/vpp2_expert.yaml
CUDA_VISIBLE_DEVICES=0 wrist-serve \
  --config configs/envs/franka/vpp2_stitch.yaml --host 0.0.0.0 --port 8097
```

### Cosmos3 Nano-DROID + Stitch

Use the Cosmos environment installed above:

```bash
source third_party/cosmos-framework/.venv/bin/activate
export USE_TF=0
export COSMOS3_NANO_CHECKPOINT=$PWD/weights/cosmos3-nano-droid
export STITCH_CHECKPOINT=$PWD/checkpoints/stitch/cosmos3_nano_stitch.pt
export STITCH_TRAINING_CONFIG=$PWD/configs/stitch/train/cosmos3_nano_expert.yaml
CUDA_VISIBLE_DEVICES=0 wrist-serve \
  --config configs/envs/franka/cosmos3_nano_stitch.yaml --host 0.0.0.0 --port 8097
```

### RGB VGGT (dual)

For VERA-DROID or VPP2, use the same video model exports from its block above,
then select the RGB readout:

```bash
export VGGT_CHECKPOINT=$PWD/checkpoints/vggt_expert.pt
CUDA_VISIBLE_DEVICES=0 wrist-serve \
  --config configs/envs/franka/vera_vggt.yaml --host 0.0.0.0 --port 8097
# For VPP2, replace the config with configs/envs/franka/vpp2_vggt.yaml.
```

RGB VGGT does not use `STITCH_CHECKPOINT` or `STITCH_TRAINING_CONFIG`.

### VERA-Omni on Piper or Galaxea

Use the VERA environment and readout exports, then select the Omni video weights:

```bash
export VERA_CHECKPOINT=$PWD/weights/vera/omni-wan/video_model.dit_bf16.ckpt
export VERA_WAN14B_CKPT_ROOT=$PWD/weights/wan21
export STITCH_CHECKPOINT=$PWD/checkpoints/stitch/vera_stitch.pt
export STITCH_TRAINING_CONFIG=$PWD/configs/stitch/train/vera_expert.yaml
CUDA_VISIBLE_DEVICES=0 wrist-serve \
  --config configs/envs/piper/vera_stitch.yaml --host 0.0.0.0 --port 8097
# For Galaxea, replace piper with galaxea in the config path.
```

A `policy listening on` message means the models have loaded and the server is
accepting connections. Configure the robot client's server URL accordingly.
The provided VERA and Nano configs produce actions at 3.75 Hz, and VPP2 at
1.25 Hz. See [client setup](../clients/README.md) for deployment.
