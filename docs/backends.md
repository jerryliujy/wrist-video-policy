# Model backends

Install model code as packages (`pip install --no-deps -e /path/to/repo`) after
installing this project's environment. No runtime `sys.path` modification is used.

| Model | Imports used | Assets |
| --- | --- | --- |
| VGGT | `vggt.models.vggt.VGGT` | Camera + gripper expert checkpoint |
| VPP2 | `vpp2.inference.predict_video`, `vpp2.models.wan21_14b` | Video checkpoint and Wan2.1 VAE/CLIP/UMT5/tokenizer directory |
| VERA | `vera.video_model.link.wan_pipeline.WanPipeline`, `pipeline_base.VideoCondition`, `GenerationConfig` | Algorithm YAML and its model assets |

VPP2 uses the standalone RobotPanels sampler. One canvas is sampled once. RGB is
decoded from those same latents. Stitch takes the wrist ROI directly from latents.
VERA uses `WanPipeline.generate` to return RGB and latents without its tracker or
IDM. Its views use cover-resize and center-crop before tiling.

Install the repositories linked in the README. Their licenses apply separately.
The VERA/VPP2 environment pins Torch 2.7.0 with CUDA 12.8. Model repositories are
installed with `--no-deps` so their package metadata does not replace this stack.
`requirements.txt` supplies the runtime dependencies. `setuptools<81` preserves
VERA's `pkg_resources` import.

Cosmos Nano uses the official Cosmos-Framework environment and
`cosmos_framework.scripts.action_policy_server_robolab.RobolabPolicyService`.
Install `requirements-cosmos3.txt` in that environment for the shared server and
Stitch readout.

Nano input composition, state transformation and sampling are delegated to
Cosmos-Framework. Only generated video latents enter our Stitch pose estimator.
The joint-action prediction is not executed. Native 33×40 latent grids are
padded back to 34×46 before the training-aligned 23×40 wrist ROI extraction.

`WristVGGT` adds the original `gripper_head.predictor` MLP to the installed VGGT
backbone and preserves checkpoint parameter names. Both RGB and Stitch paths
return normalized opening. There is no signed gripper remapping.
