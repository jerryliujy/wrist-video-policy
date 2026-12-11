# VPP2 Stage-1 DMD

Use the original **49-frame Stage-1 video checkpoint** as the teacher. Set `VPP2_CHECKPOINT` to its weight file and `WAN_MODEL_DIR` to the matching Wan assets, including the tokenizer. Follow the [environment setup](../setup.md).

## Train

Set `MODEL=vpp2_stage1` and follow [Train a DMD model](README.md#train-a-dmd-model). For each observation, pass a reference camera (`reference`) and the available wrist views (`wrist`, `wrist_2`). The adapter builds the native robot panel and conditions the full noisy clip on a separate image latent.

## Run your exported student

The [inference preset](../../configs/generators/dmd/vpp2_stage1.yaml) uses four sampling steps. Keep `WAN_MODEL_DIR` set and point `VPP2_DMD_CHECKPOINT` to your own export:

```bash
export VPP2_DMD_CHECKPOINT="$RUN/step_000400/video_model.pth"
```

```bash
python -m world_to_pose.generators.dmd \
  --config configs/generators/dmd/vpp2_stage1.yaml \
  --image reference external.png --image wrist wrist.png \
  --prompt "put the cup on the plate" --output outputs/dmd/vpp2-example
```
