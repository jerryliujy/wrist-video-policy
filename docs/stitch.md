# Train Stitch

Stitch training requires only RGB video inputs. We welcome experiments with
different datasets.

Fill in `configs/stitch/train/base.yaml`:

```yaml
paths:
  expert_checkpoint: /path/to/expert_vggt.pt
encoder:
  checkpoint: /path/to/Wan2.1_VAE.pth
data:
  root: /path/to/datasets
```

The frozen expert VGGT supplies pose and gripper supervision. Use the matching
camera-and-gripper checkpoint. Dataset readers load RGB and episode/timestamp metadata only. Camera poses,
calibration and dataset gripper labels are not required. Configure dataset locations in
`configs/stitch/data/sources.yaml` and the validation manifest in the base config.

For VPP2:

```bash
stitch-probe --config configs/stitch/train/vpp2_expert.yaml --out-dir outputs/probe_vpp2

torchrun --standalone --nproc_per_node=8 -m stitch.training.cli \
  --config configs/stitch/train/vpp2_expert.yaml \
  --stitch-init outputs/probe_vpp2/best_stitch.pt --output-dir outputs/vpp2
```

For VERA, use `vera_expert.yaml`. For Nano, use `cosmos3_nano_expert.yaml`
and set its `encoder.checkpoint` to the Nano directory containing `vae/`.
Use separate probe/output directories for each model.
`--stitch-init` uses the layer selected by the probe. Set batch size, learning rate,
training length and W&B in the base config. Append `--resume` to continue training.

Export for inference:

```bash
stitch-export --checkpoint /path/to/model.pt \
  --training-config /path/to/training_config.yaml --output weights/my_stitch
```

Set `generator.method` to `vera`, `vpp2` or `cosmos3_nano`. Each policy's
`image_layout()` supplies its RGB preparation and latent extraction for training,
probe and inference.

Set `data.latent_stride` to match `generator.latent_stride` (default 4).
To add data, register its reader in `stitch/data/dataset.py` and add its settings
to `configs/stitch/data/sources.yaml`. `DataModule` handles loading and batching.

The validation manifest lists fixed RGB windows and holds their episodes out of
training. Set its path in `data.validation_manifest`. W&B logging is enabled by
default. Run `wandb login` before training.
