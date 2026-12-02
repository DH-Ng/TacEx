# SPDX-License-Identifier: GPL-3.0-only
"""Compares reconstruction models (e.g. sim trained vs. real trained) on ball indentations with known geometry.

All models get the same pipeline (background correction, surface integration) and are scored on the same pixels:
the whole contact circle shrunk by ``--margin_px``, independent of the region a model was trained on. Does not need
Isaac Sim.

Datasets (detected automatically):

- Real calibration folder of ``calibrate_real_sensor.py`` (or ``gs_sdk``): ``catalog.csv``, ``background.png`` and
  per press ``gelsight.png`` and ``label.npz``.
- Dataset of ``collect_data.py`` (simulation).

Compare on data none of the models was trained on (default: the test/validation split).

Output (``--output_dir``): ``metrics.csv`` (per image and model), ``metrics.json`` (per dataset, ball and model) and
figures. Images without ground truth (``--images`` with ``--background``) are only plotted.

Usage:
    python compare_models.py \\
        --models sim=outputs/surface_reconstruction/model/nnmodel.pth real=CALIB_DIR/model/nnmodel.pth \\
        --datasets CALIB_DIR outputs/surface_reconstruction/dataset
"""

from __future__ import annotations

import argparse
import csv
import json
import numpy as np
import torch
from pathlib import Path

import cv2
from common import (
    DEFAULT_ROOT,
    CameraModel,
    Reconstructor,
    annotate_circle,
    annotate_sphere,
    load_model,
)

METRICS = {
    "normal_error_deg": "n[deg]",
    "inner_normal_error_deg": "inner n",
    "ring_normal_error_deg": "ring n",
    "height_mae_mm": "h MAE",
    "aligned_rmse_mm": "aligned",
    "ring_mae_mm": "ring MAE",
    "depth_ratio": "depth ratio",
    "outside_mae_mm": "outside MAE",
    "footprint_ratio": "footprint",
    "contact_iou": "contact IoU",
}


FOOTPRINT_MM = 0.05


def flat_camera(width: int, height: int, mm_per_pixel: float) -> CameraModel:
    """Orthographic equivalent used for real images: every pixel covers ``mm_per_pixel`` on the gel."""
    f = 1.0 / mm_per_pixel
    return CameraModel(width, height, fx=f, fy=f, cx=width / 2, cy=height / 2, gel_distance_mm=1.0)


def read_image(path: Path) -> np.ndarray:
    image = cv2.imread(str(path))
    if image is None:
        raise FileNotFoundError(f"Cannot read image {path}")
    return image


def split_ids(split_file: Path, split: str) -> set[str] | None:
    """Ids of the requested split, None for all samples."""
    if split == "all":
        return None
    if not split_file.is_file():
        print(f"[compare] WARNING: no {split_file.name}, using all samples (may include training data)")
        return None
    data = json.loads(split_file.read_text())
    key = "train" if split == "train" else ("val" if "val" in data else "test")
    return set(data[key])


def load_real(root: Path, args) -> tuple[CameraModel, np.ndarray, np.ndarray, list[dict]]:
    """Samples of a real calibration folder (``calibrate_real_sensor.py`` or ``gs_sdk``)."""
    background = read_image(root / "background.png")
    h, w = background.shape[:2]
    sensor_file = root / "sensor.json"
    mm_per_pixel = json.loads(sensor_file.read_text())["mm_per_pixel"] if sensor_file.is_file() else args.mm_per_pixel
    ids = split_ids(root / "train_test_split.json", args.split)
    samples = []
    with open(root / "catalog.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        reldir, diameter = row["experiment_reldir"], float(row["diameter(mm)"])
        label_path = root / reldir / "label.npz"
        if (ids is not None and reldir not in ids) or not label_path.is_file():
            continue
        label = np.load(label_path)
        gt = annotate_circle((h, w), label["center"], float(label["radius"]), diameter, mm_per_pixel, args.margin_px)
        if not gt.pop("valid") or gt["mask"].sum() < args.min_pixels:
            print(f"[compare] skipping {reldir}: contact circle too small or larger than the ball")
            continue
        samples.append({"id": reldir, "diameter_mm": diameter, "image": root / reldir / "gelsight.png", **gt})
    return flat_camera(w, h, mm_per_pixel), background, np.zeros((h, w)), samples


def load_sim(root: Path, args) -> tuple[CameraModel, np.ndarray, np.ndarray, list[dict]]:
    """Samples of ``collect_data.py``. Ground truth of the whole contact from the ball pose."""
    raw = root / "raw"
    cam = CameraModel(**json.loads((raw / "meta.json").read_text())["camera"])
    background = read_image(raw / "background.png")
    gel_map, rest = np.load(raw / "gel_map.npy"), np.load(raw / "rest_height.npy")
    ids = split_ids(root / "annotated" / "split.json", args.split)
    kernel = np.ones((2 * args.margin_px + 1,) * 2, np.uint8)
    samples = []
    with open(raw / "catalog.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        if ids is not None and row["sample_id"] not in ids:
            continue
        center = np.array([float(row[f"center_{axis}_mm"]) for axis in "xyz"])
        diameter = float(row["diameter_mm"])
        gt = annotate_sphere(cam, center, diameter / 2.0, gel_map)
        mask = cv2.erode(gt["contact_mask"].astype(np.uint8), kernel).astype(bool)
        if mask.sum() < args.min_pixels:
            continue
        samples.append({
            "id": row["sample_id"],
            "diameter_mm": diameter,
            "image": raw / "images" / f"{row['sample_id']}.png",
            "mask": mask,
            "contact": gt["contact_mask"],
            "gradients": gt["gradients"],
            "height_mm": gt["height_mm"],
            "depth_mm": gt["depth_mm"],
        })
    return cam, background, rest, samples


def make_predictor(net, cam: CameraModel, background: np.ndarray, rest: np.ndarray, args) -> Reconstructor:
    """Gradients and height map of a model for images of one sensor (camera, background, rest gel)."""
    return Reconstructor(
        net,
        cam,
        background,
        rest,
        device=args.device,
        bg_threshold=None if args.no_bg_mask else args.bg_threshold,
        bias_correction=not args.no_bias_correction,
    )


def compute_metrics(
    sample: dict, gradients: np.ndarray, height: np.ndarray, ring_fraction: float, rest: np.ndarray, margin_px: int = 4
) -> dict:
    """Errors of a reconstruction. ``outside_*`` and ``footprint_ratio`` compare it with the object on an undeformed
    gel, i.e. they count the deformation of the gel around the contact as error."""
    mask, true_h, true_g = sample["mask"], sample["height_mm"], sample["gradients"]
    n1, n2 = (np.dstack([-g, np.ones(mask.shape)]) for g in (gradients, true_g))
    cos = (n1 * n2).sum(-1) / (np.linalg.norm(n1, axis=-1) * np.linalg.norm(n2, axis=-1))
    angle = np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))
    ring = mask & (true_h >= true_h[mask].min() * ring_fraction)
    inner = mask & ~ring

    def mean(values: np.ndarray, region: np.ndarray) -> float:
        return float(values[region].mean()) if region.any() else float("nan")

    error = height - true_h
    contact = sample["contact"]
    target = np.where(contact, true_h, rest)
    kernel = np.ones((2 * margin_px + 1,) * 2, np.uint8)
    outside = ~cv2.dilate(contact.astype(np.uint8), kernel).astype(bool)
    # area deeper than FOOTPRINT_MM, relative to the object's (> 1: the reconstruction is widened)
    true_area = np.count_nonzero(rest - target > FOOTPRINT_MM)
    footprint = np.count_nonzero(rest - height > FOOTPRINT_MM) / true_area if true_area else float("nan")
    return {
        "normal_error_deg": mean(angle, mask),
        "inner_normal_error_deg": mean(angle, inner),
        "ring_normal_error_deg": mean(angle, ring),
        "height_mae_mm": mean(np.abs(error), mask),
        # without the constant offset (uses the ground truth)
        "aligned_rmse_mm": float(np.std(error[mask])),
        "ring_mae_mm": mean(np.abs(error), ring),
        # height range inside the contact, independent of the offset
        "depth_ratio": float(np.ptp(height[mask]) / max(np.ptp(true_h[mask]), 1e-6)),
        "outside_mae_mm": mean(np.abs(height - rest), outside),
        "footprint_ratio": float(footprint),
    }


def save_figure(path: Path, title: str, image: np.ndarray, heights: dict[str, np.ndarray], sample: dict | None):
    """Image, height maps (and errors) per model, and a cross section through the contact."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    truth = None if sample is None else np.where(sample["mask"], sample["height_mm"], np.nan)
    shown = ({} if truth is None else {"ground truth (contact)": truth}) | heights
    columns = len(shown) + 1
    rows = 2 if truth is None else 3
    fig = plt.figure(figsize=(4.2 * columns, 3.2 * rows))
    grid = fig.add_gridspec(rows, columns)
    ax = fig.add_subplot(grid[0, 0])
    ax.imshow(image[..., ::-1])
    ax.set_title("tactile image")
    ax.axis("off")
    values = np.concatenate([h[np.isfinite(h)] for h in shown.values()])
    vmin, vmax = np.percentile(values, [0.2, 99.8])
    for col, (name, height) in enumerate(shown.items(), start=1):
        ax = fig.add_subplot(grid[0, col])
        fig.colorbar(ax.imshow(height, vmin=vmin, vmax=vmax), ax=ax, fraction=0.035)
        ax.set_title(f"{name}: height (mm)")
        ax.axis("off")

    if truth is None:
        # row with the largest height variation over all models
        row = int(np.argmax(sum(np.ptp(h, axis=1) for h in heights.values())))
    else:
        errors = {name: np.where(sample["mask"], h - sample["height_mm"], np.nan) for name, h in heights.items()}
        limit = max(max(np.nanmax(np.abs(e)) for e in errors.values()), 1e-3)
        for col, (name, error) in enumerate(errors.items(), start=2):
            ax = fig.add_subplot(grid[1, col])
            fig.colorbar(ax.imshow(error, cmap="RdBu_r", vmin=-limit, vmax=limit), ax=ax, fraction=0.035)
            ax.set_title(f"{name} - truth (mm)")
            ax.axis("off")
        row = int(np.median(np.nonzero(truth <= np.nanmin(truth) + 0.02)[0]))

    ax = fig.add_subplot(grid[-1, :])
    if truth is not None:
        ax.plot(truth[row], color="black", lw=2.5, label="ground truth (contact)")
    for name, height in heights.items():
        ax.plot(height[row], lw=1.5, label=name)
    ax.set_xlabel("image column (px)")
    ax.set_ylabel("height (mm)")
    ax.set_title(f"cross section along image row {row}")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Compare surface reconstruction models on ball indentations.")
    parser.add_argument("--models", type=str, nargs="+", required=True, metavar="NAME=PATH")
    parser.add_argument("--datasets", type=str, nargs="*", default=[], help="real calibration or sim dataset folders")
    parser.add_argument("--split", choices=["test", "train", "all"], default="test", help="test = val for sim data")
    parser.add_argument("--images", type=str, nargs="*", default=[], help="images without ground truth")
    parser.add_argument("--background", type=str, help="no-contact image belonging to --images")
    parser.add_argument("--mm_per_pixel", type=float, default=0.0634, help="of real images without sensor.json")
    parser.add_argument("--margin_px", type=int, default=4, help="shrink the contact circle (label uncertainty)")
    parser.add_argument("--min_pixels", type=int, default=50)
    parser.add_argument("--ring_fraction", type=float, default=0.4, help="ring: below this fraction of the depth")
    parser.add_argument("--no_bias_correction", action="store_true", help="do not subtract the background prediction")
    parser.add_argument(
        "--no_bg_mask", action="store_true", help="also integrate gradients where the image equals the background"
    )
    parser.add_argument("--bg_threshold", type=float, default=8.0, help="color difference (8 bit) counting as contact")
    parser.add_argument("--num_figures", type=int, default=4, help="per dataset")
    parser.add_argument("--output_dir", type=str, default=f"{DEFAULT_ROOT}/model_comparison")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if not args.datasets and not args.images:
        parser.error("pass --datasets and/or --images")
    if args.images and not args.background:
        parser.error("--images needs --background")

    nets = {}
    for entry in args.models:
        name, separator, path = entry.partition("=")
        if not separator or name in nets:
            parser.error(f"--models expects unique NAME=PATH entries, got '{entry}'")
        nets[name] = load_model(path, args.device)

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    results, summary = [], {}
    names = [Path(d).resolve().name for d in args.datasets]
    for index, root in enumerate(map(Path, args.datasets)):
        # folder name as label, numbered if two datasets have the same one
        dataset = names[index] if names.count(names[index]) == 1 else f"{names[index]}_{index}"
        if (root / "raw" / "catalog.csv").is_file():
            cam, background, rest, samples = load_sim(root, args)
        elif (root / "catalog.csv").is_file():
            cam, background, rest, samples = load_real(root, args)
        else:
            raise FileNotFoundError(f"{root} is neither a real calibration folder nor a sim dataset.")
        if not samples:
            raise RuntimeError(f"No usable samples in {root} (split '{args.split}'). Are the images labeled?")
        predictors = {name: make_predictor(net, cam, background, rest, args) for name, net in nets.items()}
        figure_ids = set(np.linspace(0, len(samples) - 1, min(args.num_figures, len(samples))).astype(int))
        rows = []
        for i, sample in enumerate(samples):
            image = read_image(sample["image"])
            heights = {}
            for name, predictor in predictors.items():
                gradients, heights[name] = predictor(image)
                metrics = compute_metrics(sample, gradients, heights[name], args.ring_fraction, rest, args.margin_px)
                predicted = predictor.contact(image, heights[name])
                union = np.count_nonzero(predicted | sample["contact"])
                metrics["contact_iou"] = np.count_nonzero(predicted & sample["contact"]) / max(union, 1)
                rows.append({
                    "dataset": dataset,
                    "sample": sample["id"],
                    "diameter_mm": sample["diameter_mm"],
                    "depth_mm": sample["depth_mm"],
                    "model": name,
                    **metrics,
                })
            if i in figure_ids:
                title = f"{dataset} / {sample['id']}: ball {sample['diameter_mm']:g} mm"
                stem = f"{dataset}_{sample['id']}".replace("/", "_")
                save_figure(out / f"{stem}.png", title, image, heights, sample)
        results += rows

        groups = {f"ball_{d:g}mm": d for d in sorted({r["diameter_mm"] for r in rows})} | {"all": None}
        summary[dataset] = {}
        for group, diameter in groups.items():
            summary[dataset][group] = {}
            for name in nets:
                selection = [r for r in rows if r["model"] == name and diameter in (None, r["diameter_mm"])]
                means = {m: float(np.nanmean([r[m] for r in selection])) for m in METRICS}
                summary[dataset][group][name] = {"num_samples": len(selection), **means}

        print(f"\n[compare] {dataset} ({len(samples)} images), heights in mm")
        print(f"{'ball':<12}{'model':<14}" + "".join(f"{title:>13}" for title in METRICS.values()))
        for group, models in summary[dataset].items():
            for name, values in models.items():
                print(f"{group:<12}{name:<14}" + "".join(f"{values[m]:>13.3f}" for m in METRICS))

    if args.images:
        background = read_image(Path(args.background))
        h, w = background.shape[:2]
        cam, rest = flat_camera(w, h, args.mm_per_pixel), np.zeros((h, w))
        predictors = {name: make_predictor(net, cam, background, rest, args) for name, net in nets.items()}
        for path in map(Path, args.images):
            image = read_image(path)
            if image.shape != background.shape:
                raise ValueError(f"{path} and the background have different sizes.")
            heights = {name: predictor(image)[1] for name, predictor in predictors.items()}
            save_figure(out / f"image_{path.stem}.png", path.name, image, heights, None)

    if results:
        with open(out / "metrics.csv", "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=results[0].keys())
            writer.writeheader()
            writer.writerows(results)
        (out / "metrics.json").write_text(json.dumps({"args": vars(args), "metrics": summary}, indent=2))
    print(f"\n[compare] DONE: results in {out.resolve()}")


if __name__ == "__main__":
    main()
