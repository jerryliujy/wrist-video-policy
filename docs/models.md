# Model index

## Video generators

| Video model | Generator config | Stitch training config |
| --- | --- | --- |
| VERA-Omni | [vera_omni.yaml](../configs/generators/vera_omni.yaml) | [vera_expert.yaml](../configs/stitch/train/vera_expert.yaml) |
| VERA-DROID | [vera_droid.yaml](../configs/generators/vera_droid.yaml) | [vera_expert.yaml](../configs/stitch/train/vera_expert.yaml) |
| VPP2 Stage-1 | [vpp2.yaml](../configs/generators/vpp2.yaml) | [vpp2_expert.yaml](../configs/stitch/train/vpp2_expert.yaml) |
| Cosmos3 Nano-DROID | [cosmos3_nano.yaml](../configs/generators/cosmos3_nano.yaml) | [cosmos3_nano_expert.yaml](../configs/stitch/train/cosmos3_nano_expert.yaml) |

## Distilled models

See the [DMD model](dmd/README.md) for training recipes, weight availability and per-model guides.

## Model weights

| Model | Download |
| --- | --- |
| Expert VGGT | [vggt_expert.pt](https://huggingface.co/liujingyuan/wrist-video-policy/resolve/main/vggt_expert.pt) |
| VERA Stitch | [vera_stitch.pt](https://huggingface.co/liujingyuan/wrist-video-policy/resolve/main/stitch/vera_stitch.pt) |
| VPP2 Stitch | [vpp2_stitch.pt](https://huggingface.co/liujingyuan/wrist-video-policy/resolve/main/stitch/vpp2_stitch.pt) |
| Cosmos3 Nano-DROID Stitch | [cosmos3_nano_stitch.pt](https://huggingface.co/liujingyuan/wrist-video-policy/resolve/main/stitch/cosmos3_nano_stitch.pt) |
