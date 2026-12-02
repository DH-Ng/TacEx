"""Generates random variants of Gelsight sensor background frames (sensor without contact) for Taxim.

As a base the background frame from the Taxim calibration is used.
Use several different real no-contact frames as base to generate more realistic variants.

Note: to add defects such as scratches or bubbles, maybe use Diffusion model?

    python scripts/tools/generate_taxim_backgrounds.py --background frame0.png frame1.png --out backgrounds
    python scripts/tools/generate_taxim_backgrounds.py --out backgrounds  # variants of the Taxim calibration frame

Use the output folder as ``TaximRandomizationCfg.background_dir``. Needs only numpy and OpenCV.
"""

from __future__ import annotations

import argparse
import numpy as np
from pathlib import Path

import cv2

DEFAULT_CALIB = (
    Path(__file__).resolve().parents[2]
    / "source/tacex_assets/tacex_assets/data/Sensors/GelSight_Mini/calibs/taxim/640x480"
)


def load_frame(path: Path) -> np.ndarray:
    """BGR image in [0, 1]. npy files have to be in RGB order (as for ``TaximSimulatorCfg.background_img_path``)."""
    if path.suffix.lower() == ".npy":
        img = np.load(path)
        if img.ndim == 3:
            img = img[..., ::-1]
    else:
        img = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(f"Could not read image {path}")
    if img.ndim != 3 or img.shape[2] != 3:
        raise ValueError(f"Image {path} has shape {img.shape}, expected (height, width, 3).")
    return img.astype(np.float32) / (255.0 if img.dtype == np.uint8 else 1.0)


def random_variant(base: np.ndarray, rng: np.random.Generator, args) -> np.ndarray:
    h, w = base.shape[:2]

    def smooth_field(std: float) -> np.ndarray:
        """Low-frequency random field per color channel."""
        field = rng.normal(0, std, (4, 5, 3)).astype(np.float32)
        return cv2.resize(field, (w, h), interpolation=cv2.INTER_CUBIC)

    gain = rng.uniform(1 - args.gain, 1 + args.gain, 3)
    img = base * gain * (1 + smooth_field(args.shading)) + smooth_field(args.offset)
    dx, dy = rng.uniform(-args.shift, args.shift, 2) * w
    img = cv2.warpAffine(
        img.astype(np.float32), np.float32([[1, 0, dx], [0, 1, dy]]), (w, h), borderMode=cv2.BORDER_REFLECT
    )
    return (img + rng.normal(0, args.noise, img.shape)).clip(0, 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--background", type=Path, nargs="+", default=None, help="Frame(s) to vary. Default: Taxim calibration frame."
    )
    parser.add_argument("--calib", type=Path, default=DEFAULT_CALIB, help="Calibration folder for the default frame.")
    parser.add_argument("--out", type=Path, required=True, help="Output folder.")
    parser.add_argument("--num", type=int, default=200, help="Total number of images.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--gain", type=float, default=0.15, help="Max relative change of a color channel.")
    parser.add_argument("--shading", type=float, default=0.06, help="Std of the smooth multiplicative field.")
    parser.add_argument("--offset", type=float, default=0.02, help="Std of the smooth additive field.")
    parser.add_argument("--shift", type=float, default=0.0125, help="Max translation, relative to the image width.")
    parser.add_argument("--noise", type=float, default=0.004, help="Std of the pixel noise.")
    args = parser.parse_args()

    if args.background is None:
        # stored in BGR order
        f0 = np.load(args.calib / "dataPack.npz", allow_pickle=True)["f0"]
        bases = [f0.astype(np.float32) / 255.0]
    else:
        bases = [load_frame(path) for path in args.background]

    # the randomization loads the whole folder, so leftovers of earlier runs would be mixed in
    if args.out.exists() and any(args.out.iterdir()):
        parser.error(f"Output folder {args.out} is not empty.")
    args.out.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(args.seed)
    for i in range(args.num):
        img = random_variant(bases[i % len(bases)], rng, args)
        cv2.imwrite(str(args.out / f"{i:04d}.png"), (img * 255).round().astype(np.uint8))
    source = "Taxim calibration frame" if args.background is None else f"{len(bases)} given frame(s)"
    print(f"Wrote {args.num} backgrounds based on the {source} to {args.out}")


if __name__ == "__main__":
    main()
