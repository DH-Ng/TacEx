# SPDX-License-Identifier: GPL-3.0-only
"""Collects ball indentation data in simulation and annotates it from the known sphere pose.

Output (``--output_dir``)::

    raw/meta.json                 camera model and simulation settings
    raw/background.png            tactile image without contact
    raw/gel_map.npy               undeformed gel (mm)
    raw/rest_height.npy           undeformed gel as rendered by Taxim (mm)
    raw/catalog.csv               one row per sample: ball diameter, sphere center, indentation depth
    raw/images/<id>.png           tactile image
    raw/height_maps/<id>.npy      height map rendered by the sensor camera (mm)
    annotated/labels/<id>.npz     center_px, contact_radius_px, label_radius_px, mask, gxy_angles (of mask pixels)
    annotated/previews/<id>.png   image with the contact circle (blue) and the labeled region (green)
    annotated/split.json          train/validation split of the sample ids

Usage:
    python collect_data.py --headless --num_envs 16 --num_samples 800
    python collect_data.py --headless --gel_shape dome --output_dir outputs/surface_reconstruction/dataset_dome
"""

from __future__ import annotations

import argparse
import contextlib

from common import DEFAULT_ROOT

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser(description="Collect and annotate simulated ball indentation data.")
parser.add_argument("--output_dir", type=str, default=f"{DEFAULT_ROOT}/dataset")
parser.add_argument("--num_samples", type=int, default=800)
parser.add_argument("--num_envs", type=int, default=16)
parser.add_argument("--ball_diameters", type=float, nargs="+", default=[3.0, 4.0, 5.0, 6.0, 8.0], help="in mm")
parser.add_argument("--depth_range", type=float, nargs=2, default=[0.2, 1.5], help="indentation depth in mm")
parser.add_argument(
    "--conform_fraction",
    type=float,
    default=None,
    help=(
        "Label pixels where the ball is deeper than this fraction of the indentation depth. Default: where Taxim lets"
        " the gel lie on the ball (gaussian: its contact_scale). 0 labels the whole contact circle."
    ),
)
parser.add_argument("--mask_erosion_px", type=int, default=3, help="shrink the labeled region by this many pixels")
parser.add_argument("--min_label_pixels", type=int, default=30)
parser.add_argument("--val_fraction", type=float, default=0.2)
parser.add_argument(
    "--gel_shape",
    type=str,
    default="calib",
    help="calib (gelmap.npy of the calibration), flat, dome, cylinder_x, cylinder_y, tilt, wave or a gelmap .npy",
)
parser.add_argument("--gel_amplitude_mm", type=float, default=1.0, help="height range of the procedural gel shapes")
parser.add_argument(
    "--contact_scale",
    type=float,
    default=None,
    help=(
        "Override Taxim's contact_scale (calibration: 0.4). The gel lies on the object where the penetration exceeds"
        " this fraction of the pressing depth; 0 = on the whole contact area."
    ),
)
parser.add_argument("--with_shadow", action="store_true", help="simulate Taxim shadows")
parser.add_argument("--no_previews", action="store_true")
parser.add_argument("--overwrite", action="store_true", help="delete an existing dataset in --output_dir")
parser.add_argument("--seed", type=int, default=0)
parser.add_argument(
    "--deform_model",
    choices=["gaussian", "sheet"],
    default="gaussian",
    help="Taxim gel deformation: its Gaussian blurs or the experimental stretched sheet",
)
parser.add_argument("--sheet_length_mm", type=float, default=0.6, help="sheet: decay length around contacts")
parser.add_argument("--sheet_bending_mm", type=float, default=0.0, help="sheet: bending stiffness")
add_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.enable_cameras = True

simulation = contextlib.ExitStack()
simulation.enter_context(launch_simulation(None, args_cli))
import omni.kit.app

simulation_app = omni.kit.app.get_app()

"""Rest everything follows."""

import csv
import json
import numpy as np
import shutil
import traceback
from pathlib import Path

import cv2
from common import annotate_sphere
from tactile_scene import TactileScene, sphere_name

MAX_RENDER_ERROR_MM = 0.02
"""Largest accepted mean difference between the rendered and the analytic height map inside the contact."""


def sample_sphere(rng: np.random.Generator, cam, gel_map: np.ndarray) -> tuple[float, np.ndarray]:
    """Random ball diameter and sphere center (camera frame, mm) with the contact center inside the image."""
    diameter = float(rng.choice(args_cli.ball_diameters))
    radius = diameter / 2.0
    low, high = args_cli.depth_range
    high = min(high, 0.9 * radius)
    depth = rng.uniform(min(low, high), high)
    contact_radius_px = np.sqrt(radius**2 - (radius - depth) ** 2) * cam.fx / cam.gel_distance_mm
    margin = 0.5 * contact_radius_px
    u = rng.uniform(margin, cam.width - margin)
    v = rng.uniform(margin, cam.height - margin)
    surface = cam.gel_distance_mm + gel_map[int(v), int(u)]  # distance to the gel at the contact center
    x = (u - cam.cx) / cam.fx * surface
    y = (v - cam.cy) / cam.fy * surface
    return diameter, np.array([x, y, surface - depth + radius])


def main():
    out = Path(args_cli.output_dir)
    raw, annotated = out / "raw", out / "annotated"
    if raw.exists() or annotated.exists():
        if not args_cli.overwrite:
            raise FileExistsError(f"{out} already contains a dataset, pass --overwrite to replace it.")
        shutil.rmtree(raw, ignore_errors=True)
        shutil.rmtree(annotated, ignore_errors=True)
    for directory in (raw / "images", raw / "height_maps", annotated / "labels", annotated / "previews"):
        directory.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(args_cli.seed)
    scene = TactileScene(
        args_cli.num_envs,
        args_cli.ball_diameters,
        device=args_cli.device,
        with_shadow=args_cli.with_shadow,
        gel_shape=args_cli.gel_shape,
        gel_amplitude_mm=args_cli.gel_amplitude_mm,
        contact_scale=args_cli.contact_scale,
        deformation={
            "deform_model": args_cli.deform_model,
            "sheet_length_mm": args_cli.sheet_length_mm,
            "sheet_bending_mm": args_cli.sheet_bending_mm,
        },
    )
    cam = scene.camera_model
    # the sheet decides itself where it touches the object, by default only these pixels are labeled
    sheet = args_cli.deform_model == "sheet"
    default_conform = 0.0 if sheet else scene.contact_scale
    conform = default_conform if args_cli.conform_fraction is None else args_cli.conform_fraction

    gel_map = scene.gel_map_mm
    cv2.imwrite(str(raw / "background.png"), scene.background_bgr)
    np.save(raw / "gel_map.npy", gel_map)
    np.save(raw / "rest_height.npy", scene.rest_height_mm)
    meta = {
        "camera": cam.to_dict(),
        "ball_diameters_mm": args_cli.ball_diameters,
        "depth_range_mm": args_cli.depth_range,
        "with_shadow": args_cli.with_shadow,
        "contact_scale": scene.contact_scale,
        "gel_shape": args_cli.gel_shape,
        "gel_amplitude_mm": args_cli.gel_amplitude_mm,
        "taxim_contact_scale": scene.contact_scale,
        "taxim_pixmm": scene.pixmm,
        "deform_model": args_cli.deform_model,
        "sheet_length_mm": args_cli.sheet_length_mm,
        "sheet_bending_mm": args_cli.sheet_bending_mm,
        "conform_fraction": conform,
        "mask_erosion_px": args_cli.mask_erosion_px,
    }
    (raw / "meta.json").write_text(json.dumps(meta, indent=2))

    rows, errors, skipped = [], [], 0
    erosion = np.ones((2 * args_cli.mask_erosion_px + 1,) * 2, np.uint8)
    while len(rows) < args_cli.num_samples and simulation_app.is_running():
        samples = [sample_sphere(rng, cam, gel_map) for _ in range(scene.num_envs)]
        scene.place([(sphere_name(d), center, np.array([1.0, 0.0, 0.0, 0.0])) for d, center in samples])
        obs = scene.capture()
        num_accepted_before = len(rows)

        for env_id, (diameter, center) in enumerate(samples):
            if len(rows) >= args_cli.num_samples:
                break
            gt = annotate_sphere(cam, center, diameter / 2.0, gel_map)
            height = obs["height_mm"][env_id]

            # the rendered depth has to agree with the analytic sphere, otherwise the labels are wrong
            visible = gt["height_mm"] < -0.02
            error = float(np.abs(height - gt["height_mm"])[visible].mean())
            if error > MAX_RENDER_ERROR_MM:
                raise RuntimeError(
                    f"Rendered and analytic height differ by {error:.3f} mm (env {env_id}, ball {diameter} mm)."
                    " Camera convention is wrong or the renderer lags behind (see TactileScene.render_steps)."
                )

            # Taxim's rule: the gel lies on the object where the penetration exceeds a fraction of the pressing depth
            # (the largest depth below the highest point of the gel)
            press_depth = -gt["height_mm"].min()
            mask = gt["contact_mask"] & (gel_map - gt["height_mm"] > conform * press_depth)
            if sheet and args_cli.conform_fraction is None:
                mask &= obs["touching"][env_id]
            mask = cv2.erode(mask.astype(np.uint8), erosion).astype(bool)
            if mask.sum() < args_cli.min_label_pixels:
                skipped += 1
                continue
            errors.append(error)

            sample_id = f"{len(rows):06d}"
            image = obs["image_bgr"][env_id]
            # -- raw data
            cv2.imwrite(str(raw / "images" / f"{sample_id}.png"), image)
            np.save(raw / "height_maps" / f"{sample_id}.npy", height.astype(np.float32))
            # -- annotation
            label_radius_px = float(np.sqrt(mask.sum() / np.pi))  # equivalent radius (region may leave the image)
            np.savez_compressed(
                annotated / "labels" / f"{sample_id}.npz",
                center_px=gt["center_px"],
                contact_radius_px=gt["contact_radius_px"],
                contact_mask=gt["contact_mask"],
                label_radius_px=label_radius_px,
                mask=mask,
                gxy_angles=np.arctan(gt["gradients"][mask]).astype(np.float32),
            )
            if not args_cli.no_previews:
                preview = image.copy()
                center_px = tuple(int(round(c)) for c in gt["center_px"])
                cv2.circle(preview, center_px, int(round(gt["contact_radius_px"])), (255, 0, 0), 1)
                contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                cv2.drawContours(preview, contours, -1, (0, 255, 0), 1)
                cv2.drawMarker(preview, center_px, (255, 0, 0), cv2.MARKER_CROSS, 5, 1)
                cv2.imwrite(str(annotated / "previews" / f"{sample_id}.png"), preview)
            rows.append(
                {
                    "sample_id": sample_id,
                    "diameter_mm": diameter,
                    "center_x_mm": center[0],
                    "center_y_mm": center[1],
                    "center_z_mm": center[2],
                    "depth_mm": gt["depth_mm"],
                    "env_id": env_id,
                }
            )

        if len(rows) == num_accepted_before:
            raise RuntimeError("No sample of a whole batch was usable, check --depth_range and --min_label_pixels.")
        print(f"[collect] {len(rows)}/{args_cli.num_samples} samples", flush=True)

    with open(raw / "catalog.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    ids = [row["sample_id"] for row in rows]
    perm = rng.permutation(len(ids))
    num_val = max(1, int(round(args_cli.val_fraction * len(ids))))
    split = {"train": sorted(ids[i] for i in perm[num_val:]), "val": sorted(ids[i] for i in perm[:num_val])}
    (annotated / "split.json").write_text(json.dumps(split, indent=2))

    print(
        f"[collect] DONE: {len(rows)} samples in {out.resolve()} (skipped {skipped} with too small contact).\n"
        f"[collect] rendered vs. analytic height in contact: mean {np.mean(errors) * 1000:.2f} um,"
        f" worst sample {np.max(errors) * 1000:.2f} um",
        flush=True,
    )


if __name__ == "__main__":
    try:
        main()
    except Exception:
        print(traceback.format_exc(), flush=True)
        raise
    finally:
        TactileScene.close_active()
        simulation.close()
