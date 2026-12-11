# VERA-DROID DMD model

This is the EMA video student from the **DMD-only** run initialized from VERA-DROID, training step 400. The training windows come from DROID success and failure episodes. Inference needs the student DiT, the frozen Wan2.1-I2V-14B-480P VAE, CLIP and text encoder, and the UMT5 tokenizer. The teacher, training critic, optimizer and a robot are unnecessary.

## Train

Set `MODEL=vera_droid` and follow [Train a DMD model](README.md#train-a-dmd-model). Point `VERA_DROID_CKPT_DIR` to the **original** teacher directory containing `video_model.ckpt` and `VERA_WAN14B_CKPT_ROOT` to the matching Wan assets. Use `reference`, `reference_2` and `wrist` as the synchronized camera keys in the manifest. To run your own export, set `VERA_DROID_DMD_DIR="$RUN/step_000400"`.

## Inputs and outputs

Supply one synchronized RGB frame from each camera in this order: left external (`reference`), right external (`reference_2`), wrist (`wrist`). Each view is resized to cover 192 × 128 and center-cropped, then the views are tiled horizontally. Pass the task instruction unchanged. The sampler keeps the encoded observation clean at timestep zero. It predicts clean future latents four times, drawing fresh noise between predictions. With shift 3 the future timestep labels are 1000, 900, 750 and 500. Each step evaluates the student once with the positive prompt. There is no separate CFG branch.

One call returns the input and 32 future frames per camera at 15 Hz (about 2.13 s of future motion), plus the latent sequence with one condition slot and eight future slots. Video inference produces no robot action. A downstream VGGT or Stitch readout can consume the same output contract.

## Run from the repository root

Follow the [VERA environment instructions](../setup.md). The upstream VERA revision used to check the sampler interface was `fe8561aaa3783230d01d696987992f7eeacb2e12`. No private distillation package is needed. Place the step-400 student file in `checkpoints/dmd/vera-droid-4step/video_model.ckpt`.

```bash
hf download Wan-AI/Wan2.1-I2V-14B-480P --local-dir weights/wan21 \
  --include config.json Wan2.1_VAE.pth models_t5_umt5-xxl-enc-bf16.pth \
            models_clip_open-clip-xlm-roberta-large-vit-huge-14.pth
export VERA_WAN14B_CKPT_ROOT="$PWD/weights/wan21"
export VERA_DROID_DMD_DIR="$PWD/checkpoints/dmd/vera-droid-4step"
# For offline inference point VERA_UMT5_TOKENIZER at a local google/umt5-xxl tokenizer.
python -m world_to_pose.generators.dmd \
  --config configs/generators/dmd/vera_droid.yaml \
  --image reference left.png --image reference_2 right.png --image wrist wrist.png \
  --prompt "put the pen in the box" --output outputs/dmd/example-001
```

Use a new output directory for each example. The input PNGs go to `real/`; per-view PNGs go to `generated/{reference,reference_2,wrist}/`. Frame `0000.png` is the resized condition and frames `0001.png` to `0032.png` are predictions.

For Python, load `configs/generators/dmd/vera_droid.yaml`, pass the `generator` section to `world_to_pose.generators.build_generator`, and call `generate(sample)`. For the Franka server, use `configs/envs/franka/vera_dmd_vggt.yaml` or `configs/envs/franka/vera_dmd_stitch.yaml` with the corresponding pose-estimator weights from [setup](../setup.md). These presets change only the generator.

## Distribution

The Git project contains the sampler and portable configuration. The inference checkpoint is a separate BF16 artifact with a `state_dict` and training step; the training-only fake score is excluded. Keep the Wan auxiliary assets in their upstream repository. The [published checkpoint](https://huggingface.co/liujingyuan/wrist-video-policy/resolve/3f46edae4a2708bc5983f021fe045a1caa2e8e19/dmd/vera-droid-4step/video_model.ckpt) can be downloaded from the repository root:

```bash
hf download liujingyuan/wrist-video-policy dmd/vera-droid-4step/video_model.ckpt \
  --revision 3f46edae4a2708bc5983f021fe045a1caa2e8e19 --local-dir checkpoints
```

