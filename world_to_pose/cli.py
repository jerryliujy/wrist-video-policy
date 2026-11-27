"""Offline prediction from synchronized camera images."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from .config import load_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    predict = sub.add_parser("predict")
    predict.add_argument("--config", required=True)
    predict.add_argument("--wrist", required=True)
    predict.add_argument("--reference", required=True)
    predict.add_argument("--reference-2")
    predict.add_argument("--wrist-2")
    predict.add_argument("--prompt", required=True)
    predict.add_argument("--gripper-opening", type=float, nargs="+", required=True)
    predict.add_argument("--output", required=True)
    predict.add_argument(
        "--joints",
        type=float,
        nargs=7,
        help="Current Franka joint angles (radians); required by Nano",
    )
    args = parser.parse_args()
    config = load_config(args.config)
    from .factory import build_policy

    policy = build_policy(config)
    from .sample_schema import PipelineSample

    image_paths = {
        "wrist": args.wrist,
        "reference": args.reference,
        "reference_2": args.reference_2,
        "wrist_2": args.wrist_2,
    }
    images = {
        name: Image.open(image_paths[name]).convert("RGB")
        for name in policy.generator.camera_order
    }
    sample = PipelineSample(
        images,
        args.prompt,
        np.asarray(args.gripper_opening),
        joint_positions=None if args.joints is None else np.asarray(args.joints),
    )
    result = policy.predict(sample)
    output = Path(args.output)
    from .envs.recording import save_images, save_actions

    save_images(output, sample.images, result.video.frames)
    save_actions(output, result)
    print(output)


if __name__ == "__main__":
    main()
