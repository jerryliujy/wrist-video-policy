# Available DMD models

| Model | Train | Generate | Weights | Model guide |
| --- | --- | --- | --- | --- |
| VERA-DROID | [Recipe](../../configs/generators/dmd/train/vera_droid.yaml) | [Preset](../../configs/generators/dmd/vera_droid.yaml) | [Step-400 EMA](https://huggingface.co/liujingyuan/wrist-video-policy/resolve/3f46edae4a2708bc5983f021fe045a1caa2e8e19/dmd/vera-droid-4step/video_model.ckpt) | [Setup and usage](vera_droid.md) |

## Train a DMD model

Distribution matching distillation teaches a few-step video generator to match a pretrained teacher. The shared trainer works in rectified-flow coordinates, where sigma zero means clean data. An adapter translates that convention to the model's native timestep and prediction type.

### 1. Select the original teacher

Install the upstream code and assets for the chosen backbone using the [setup guide](../setup.md). Run the commands from the root of the wrist-video-policy checkout.

Set the environment variables listed in the selected model guide, including the path to its original teacher weights.

The teacher is frozen. The student and the trainable fake-score network (critic) each start from an independent copy of those original weights. Both train from the first iteration, with no CD initialization or pretraining phase.

### 2. Prepare training conditions

Use a train-only JSONL manifest with one synchronized observation and its original instruction per line. Image paths can be absolute or relative to the manifest. Split by episode before making this manifest and keep evaluation episodes out. For example:

```json
{"prompt":"put the cup on the plate","images":{"reference":"episode01/left.png","reference_2":"episode01/right.png","wrist":"episode01/wrist.png"}}
```

Use the camera keys in your model guide. Set `MODEL` to the recipe filename without the YAML extension.

```bash
MODEL=${MODEL:?Set MODEL to your recipe name}
CFG=configs/generators/dmd/train/$MODEL.yaml
CACHE=outputs/dmd/conditions/$MODEL
RUN=outputs/dmd/train/$MODEL
python -m world_to_pose.generators.dmd.training prepare \
  --config "$CFG" --manifest data/train.jsonl --cache "$CACHE"
```

Preparation runs the selected model's frozen encoders once. Each cached observation contains its image latent, text conditioning and CLIP features. DMD-only training draws its future from the student, so it requires no ground-truth future video or robot actions. Prepare a fresh cache when changing the encoder weights, input preprocessing or dataset.

### 3. Train and export

```bash
torchrun --standalone --nproc_per_node=8 \
  -m world_to_pose.generators.dmd.training train \
  --config "$CFG" --cache "$CACHE" --output "$RUN"
```

Use a fresh run directory. Multiple GPUs use FSDP to shard the DiTs. A single-process launch also works for models that fit in memory. Each rank processes one condition per iteration. The [shared preset](../../configs/generators/dmd/train/base.yaml) sets the optimizer learning rates, warmup, critic updates, student rollout length, EMA decay and save interval.

On a student update, the model rolls out four evaluations with gradients on the final one. The teacher and critic estimate clean latents from the **same** perturbed student output. Their normalized difference defines the student update. The critic then learns to denoise newly generated student samples (nine updates by default). The runner reads cached conditions. For reproducibility, retain your manifest and its episode split. The weighting follows [NVIDIA rCM](https://github.com/NVlabs/rcm/tree/ed3cb14dd936f92cdc9f9381af7369991509b41f).

EMA weights are saved every 200 student updates and at the final step. The two latest weight files are retained. Exports contain inference weights only; optimizer and critic state are not saved for exact training resume.

## Add another video backbone

Implement [FlowAdapter](../../world_to_pose/generators/dmd/training/flow.py) and set the YAML `adapter` field to `your_package.module:YourAdapter`. The training CLI imports this type directly. The shared trainer and losses use this interface.

| Adapter method | Responsibility |
| --- | --- |
| `load_model(trainable)`, `block_types()` | Load a fresh teacher-initialized denoiser and identify its FSDP blocks. |
| `make_encoder(device)` | Convert named RGB views and a prompt to a tensor tree. Include `image` as the device-bearing conditioning tensor. |
| `noise(condition)`, `sigmas(steps, device)` | Supply the native output shape, noise dtype and student noise schedule (terminal zero included). |
| `clean(model, x, sigma, condition, guided=...)` | Return the clean **generated** latent with the same shape as `x`. Convert timesteps, conditioning, output parameterization and teacher guidance here. |
| `export(state, step)` | Name and package EMA weights so the model's inference adapter can reload them. |

Implement a matching inference reader and register it in the [generator registry](../../world_to_pose/generators/__init__.py). Verify that training and inference agree on camera order, latent slots, timestep grid, noise dtype and weight format. A model with a different forward noising law needs a corresponding objective or coordinate conversion before it can use this RF trainer.