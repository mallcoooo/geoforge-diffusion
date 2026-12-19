"""Generate time-domain impedance models and layer picks for prepare_data.py.

Example from the repository root after installation:
    python scripts/generate.py --count 10 --output-dir runs/synthetic
    python scripts/prepare_data.py --raw-dir runs/synthetic --metadata-dir runs/metadata
"""

import argparse
from pathlib import Path

import numpy as np
from tqdm import tqdm

from geoforge_diffusion.geology import generate
from geoforge_diffusion.utils.io import read_yaml, write_json


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--config", type=Path, default=Path("configs/geology.yaml"))
    parser.add_argument("--output-dir", type=Path, default=Path("runs/synthetic"))
    parser.add_argument("--count", type=int, default=1, help="Number of samples to generate")
    parser.add_argument("--start", type=int, default=1, help="First sample number (one-based)")
    parser.add_argument("--seed", type=int, help="Override the base seed in the config")
    parser.add_argument(
        "--style", choices=["mixed", "layered", "unconformity", "clinoform"], default="mixed"
    )
    args = parser.parse_args()
    if args.count < 1 or args.start < 1 or args.start + args.count - 1 > 999999:
        parser.error("Use a positive count and sample numbers from 1 through 999999")
    cfg = read_yaml(args.config)
    seed = cfg["seed"] if args.seed is None else args.seed
    if seed < 0:
        parser.error("The base seed must be nonnegative")

    for number in tqdm(range(args.start, args.start + args.count), unit="model"):
        directory = args.output_dir / f"sample_{number:06d}"
        if directory.exists():
            raise FileExistsError(
                f"Sample already exists: {directory}. Choose another --start or --output-dir."
            )
        arrays, info = generate(cfg, seed + 100_000 * (number - 1), args.style)
        directory.mkdir(parents=True, exist_ok=False)
        write_json(directory / "metadata.json", info)
        np.savez_compressed(directory / "data.npz", **arrays)


if __name__ == "__main__":
    main()
