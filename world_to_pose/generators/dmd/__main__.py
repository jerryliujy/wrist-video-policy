"""Generate one video chunk from synchronized RGB images using the selected DMD generator."""

import argparse

import numpy as np
from PIL import Image

from ...config import load_config
from ...envs.recording import save_images
from ...generators import build_generator
from ...sample_schema import PipelineSample


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="DMD generator YAML")
    parser.add_argument(
        "--image", nargs=2, metavar=("VIEW", "PATH"), action="append", required=True,
        help="Supply a synchronized image for each view used by this model.",
    )
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    images = {name: Image.open(path).convert("RGB") for name, path in args.image}
    generator = build_generator(load_config(args.config)["generator"])
    sample = PipelineSample(images, args.prompt, np.empty(0, dtype=np.float32))
    save_images(args.output, images, generator.generate(sample).frames)


if __name__ == "__main__":
    main()
