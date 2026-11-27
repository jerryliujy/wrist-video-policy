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

### VPP2 Stage-1

```bash
hf download Haodong082399/VPP2 --local-dir weights/vpp2 \
  --include 'config.json' 'checkpoints_video/vpp2-video-stage1-49f.pth' \
            'checkpoints/Wan2.1-I2V-14B-480P/**'
export VPP2_CHECKPOINT=$PWD/weights/vpp2/checkpoints_video/vpp2-video-stage1-49f.pth
export WAN_MODEL_DIR=$PWD/weights/vpp2/checkpoints/Wan2.1-I2V-14B-480P
```

### Pose estimator

Set the readout trained for your video model:

```bash
export STITCH_CHECKPOINT=/path/to/stitch/model.pt
export STITCH_ARCHITECTURE=/path/to/stitch/architecture.yaml
```

For RGB VGGT configs, set `VGGT_CHECKPOINT=/path/to/expert_vggt.pt` instead.
Use a checkpoint containing both camera and gripper heads. The enc_blocks_5
architecture presets are `configs/pose_estimators/architectures/stitch_16ch.yaml`
for VERA and `stitch_48ch.yaml` for Nano, both with a 1024-unit gripper head.
For other readouts, use their exported `architecture.yaml`. Public readout downloads
are not available yet. [Export your trained readout](stitch.md) to these paths.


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

Run from the repository root after setting the weight paths above:

```bash
# VERA + RGB VGGT
CUDA_VISIBLE_DEVICES=0 python -m world_to_pose.envs.server \
  --config configs/envs/franka/vera_vggt.yaml --host 0.0.0.0 --port 8097

# VERA + Stitch, with the VERA readout paths set
CUDA_VISIBLE_DEVICES=0 python -m world_to_pose.envs.server \
  --config configs/envs/franka/vera_stitch.yaml --host 0.0.0.0 --port 8098

# Cosmos3 Nano + Stitch, in the Cosmos environment with the Nano readout paths set
CUDA_VISIBLE_DEVICES=0 python -m world_to_pose.envs.server \
  --config configs/envs/franka/cosmos3_nano_stitch.yaml --host 0.0.0.0 --port 8099
```

Choose one command per terminal. `wrist-serve` is the installed alias of the same
server. A `policy listening on` message means the models have loaded and the
server is accepting connections.
