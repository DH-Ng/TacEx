# SPDX-License-Identifier: GPL-3.0-only
"""Evaluates surface reconstruction in simulation: sim mesh vs. mesh reconstructed from the tactile image.

Indents spheres and the shapes of ``tactile_test_shapes`` in several envs, reconstructs the surface from the
tactile RGB image with the trained network and compares it with

- ``object``: the surface of the sim mesh as seen by the sensor camera. Evaluated in the contact area (object below
  the undeformed gel) and in the ``conforming`` part of it, where Taxim's gel lies exactly on the object.
- ``gel``: the deformed gel that Taxim actually shades (the object smoothed outside the conforming area), over the
  whole image. This is the best a reconstruction from the image can achieve, so it isolates the network error.

``contact_iou`` compares the contact area of the sim mesh with the one estimated from the reconstruction
(``common.contact_mask``).

Output (``--output_dir``): ``metrics.csv`` (per sample), ``metrics.json`` (per shape) and, with ``--debug_vis``,
figures and PLY meshes in ``debug/``. Without ``--headless``, ``--debug_vis`` also shows the real (green) and the
reconstructed (red) surface as point clouds next to each sensor.

Usage:
    python evaluate_model.py --headless --num_envs 8 --samples_per_shape 16 --debug_vis
    python evaluate_model.py --headless --gel_shape dome --output_dir outputs/surface_reconstruction/eval_dome
"""

from __future__ import annotations

import argparse
import contextlib

from common import DEFAULT_ROOT

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser(description="Evaluate surface reconstruction: sim mesh vs. reconstructed mesh.")
parser.add_argument("--model_path", type=str, default=f"{DEFAULT_ROOT}/model/nnmodel.pth")
parser.add_argument("--output_dir", type=str, default=f"{DEFAULT_ROOT}/evaluation")
parser.add_argument("--num_envs", type=int, default=8)
parser.add_argument("--samples_per_shape", type=int, default=16)
parser.add_argument("--sphere_diameters", type=float, nargs="*", default=[3.5, 5.0, 7.0], help="in mm")
parser.add_argument(
    "--shapes",
    type=str,
    nargs="*",
    default=None,
    help="USD shapes of tactile_test_shapes (name or prefix, e.g. obj_13). Default: all. Pass nothing to skip.",
)
parser.add_argument("--depth_range", type=float, nargs=2, default=[0.4, 1.2], help="indentation depth in mm")
parser.add_argument("--max_offset", type=float, default=3.0, help="max lateral offset of USD shapes in mm")
parser.add_argument("--contact_threshold", type=float, default=0.02, help="depth in mm that counts as contact")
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
parser.add_argument("--with_shadow", action="store_true", help="must match the training data")
parser.add_argument(
    "--bias_correction",
    action="store_true",
    help="Subtract the network's error on the no-contact image (as gs_sdk does). Less drift far from the contact.",
)
parser.add_argument(
    "--no_bg_mask", action="store_true", help="also integrate gradients where the image equals the background"
)
parser.add_argument("--bg_threshold", type=float, default=8.0, help="color difference (8 bit) counting as contact")
parser.add_argument(
    "--ring_fraction",
    type=float,
    default=0.4,
    help=(
        "Splits the contact into an inner part (penetration above this fraction of the pressing depth) and the outer"
        " ring (ring_* metrics). Also the fraction of the largest reconstructed deformation that counts as contact"
        " (contact_iou). Independent of --contact_scale, so that runs are comparable."
    ),
)
parser.add_argument("--debug_vis", action="store_true")
parser.add_argument("--vis_per_shape", type=int, default=2, help="samples per shape with figures and meshes")
parser.add_argument("--seed", type=int, default=1)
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
import traceback
from pathlib import Path

import cv2
from common import (
    annotate_sphere,
    contact_mask,
    gradients_from_height,
    integrate_gradients,
    load_model,
    no_contact_mask,
    predict_gradients,
)
from tactile_scene import TactileScene, sphere_name, usd_shape_names
from visualization import SurfaceMarkers, save_figure, save_meshes

METRICS = [
    "object_mae_mm",
    "object_rmse_mm",
    "object_aligned_rmse_mm",
    "object_max_depth_error_mm",
    "object_normal_error_deg",
    "conforming_mae_mm",
    "conforming_normal_error_deg",
    "ring_mae_mm",
    "ring_normal_error_deg",
    "gel_rmse_mm",
    "gel_normal_error_deg",
    "contact_iou",
]


def normal_angle_deg(g1: np.ndarray, g2: np.ndarray) -> np.ndarray:
    """Angle between the surface normals (-gx, -gy, 1) of two gradient maps."""
    n1, n2 = (np.dstack([-g, np.ones(g.shape[:2])]) for g in (g1, g2))
    cos = (n1 * n2).sum(-1) / (np.linalg.norm(n1, axis=-1) * np.linalg.norm(n2, axis=-1))
    return np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))


def compute_metrics(scene, pred_g, pred_h, true_h, true_g, gel_h, pred_contact, touching) -> dict[str, float]:
    cam, gel_map, rest = scene.camera_model, scene.gel_map_mm, scene.rest_height_mm
    thr = args_cli.contact_threshold
    kernel = np.ones((5, 5), np.uint8)
    contact = gel_map - true_h > thr
    if args_cli.deform_model == "sheet":
        conforming = contact & touching
    else:
        conforming = contact & (gel_map - true_h > scene.contact_scale * -true_h.min())
    # normals of the object are undefined at its silhouette (depth jumps) -> shrink the regions
    inner = cv2.erode(contact.astype(np.uint8), kernel).astype(bool)
    inner_conforming = cv2.erode(conforming.astype(np.uint8), kernel).astype(bool)

    outer = contact & ~(gel_map - true_h > args_cli.ring_fraction * -true_h.min())
    inner_ring = inner & outer

    def mean(values: np.ndarray, mask: np.ndarray) -> float:
        return float(values[mask].mean()) if mask.any() else float("nan")

    error = pred_h - true_h
    object_normals = normal_angle_deg(pred_g, true_g)
    union = (pred_contact | contact).sum()
    return {
        "object_mae_mm": mean(np.abs(error), contact),
        "object_rmse_mm": float(np.sqrt(mean(error**2, contact))),
        # without the unknown integration offset (uses the ground truth)
        "object_aligned_rmse_mm": float(np.std(error[contact])),
        "object_max_depth_error_mm": float(abs(pred_h[contact].min() - true_h[contact].min())),
        "object_normal_error_deg": mean(object_normals, inner),
        "conforming_mae_mm": mean(np.abs(error), conforming),
        "conforming_normal_error_deg": mean(object_normals, inner_conforming),
        "ring_mae_mm": mean(np.abs(error), outer),
        "ring_normal_error_deg": mean(object_normals, inner_ring),
        "gel_rmse_mm": float(np.sqrt(np.mean((pred_h - gel_h) ** 2))),
        "gel_normal_error_deg": mean(normal_angle_deg(pred_g, gradients_from_height(cam, gel_h)), rest - gel_h > thr),
        "contact_iou": float((pred_contact & contact).sum() / union) if union else float("nan"),
    }


def sample_placement(rng, scene, kind: str, name: str, diameter: float | None):
    """Random indentation. Returns (placement for TactileScene.place, sphere center or None)."""
    cam = scene.camera_model
    d = cam.gel_distance_mm

    def surface(x: float, y: float) -> float:
        """Distance to the undeformed gel below (x, y)."""
        u, v = cam.project_to_pixel(x, y, d)
        return d + scene.gel_map_mm[int(np.clip(v, 0, cam.height - 1)), int(np.clip(u, 0, cam.width - 1))]

    low, high = args_cli.depth_range
    if kind == "sphere":
        radius = diameter / 2.0
        high = min(high, 0.9 * radius)
        depth = rng.uniform(min(low, high), high)
        # keep the contact inside the image
        half = np.array([cam.width / cam.fx, cam.height / cam.fy]) * d / 2.0
        half -= np.sqrt(radius**2 - (radius - depth) ** 2)
        x, y = rng.uniform(-half, half)
        center = np.array([x, y, surface(x, y) - depth + radius])
        return (name, center, np.array([1.0, 0.0, 0.0, 0.0])), center
    depth = rng.uniform(low, high)
    x, y = rng.uniform(-args_cli.max_offset, args_cli.max_offset, size=2)
    yaw = rng.uniform(-np.pi, np.pi)
    # the shapes' origin is at their tip and they point to +z -> rotate 180 deg about x, then yaw about z
    quat = np.array([0.0, np.cos(yaw / 2), np.sin(yaw / 2), 0.0])
    return (name, np.array([x, y, surface(x, y) - depth]), quat), None


def select_shapes() -> list[str]:
    available = usd_shape_names()
    if args_cli.shapes is None:
        return available
    selected = []
    for pattern in args_cli.shapes:
        matches = [name for name in available if name.startswith(pattern)]
        if not matches:
            raise ValueError(f"Unknown shape '{pattern}'. Available: {available}")
        selected += [name for name in matches if name not in selected]
    return selected


def main():
    out = Path(args_cli.output_dir)
    debug_dir = out / "debug"
    out.mkdir(parents=True, exist_ok=True)
    if args_cli.debug_vis:
        debug_dir.mkdir(exist_ok=True)

    shapes = select_shapes()
    tests = [("sphere", sphere_name(d), d) for d in args_cli.sphere_diameters] + [("usd", s, None) for s in shapes]
    if not tests:
        raise ValueError("Nothing to evaluate: no sphere diameters and no shapes.")

    net = load_model(args_cli.model_path, args_cli.device)

    rng = np.random.default_rng(args_cli.seed)
    scene = TactileScene(
        args_cli.num_envs,
        args_cli.sphere_diameters,
        usd_shapes=shapes,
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
    markers = None
    if args_cli.debug_vis and not args_cli.headless:
        markers = SurfaceMarkers(cam, scene.env_origins.cpu().numpy())

    bias = 0.0
    if args_cli.bias_correction:
        background = predict_gradients(net, scene.background_bgr, args_cli.device, scene.background_bgr)
        bias = background - gradients_from_height(cam, scene.rest_height_mm)

    # jobs of all shapes are distributed over the envs
    jobs = [(test, i) for test in tests for i in range(args_cli.samples_per_shape)]
    rows = []
    for start in range(0, len(jobs), scene.num_envs):
        batch = jobs[start : start + scene.num_envs]
        samples = [sample_placement(rng, scene, *test) for test, _ in batch]
        scene.place([s[0] for s in samples] + [None] * (scene.num_envs - len(batch)))
        obs = scene.capture()

        surfaces = []
        for env_id, (((kind, name, diameter), index), (_, center)) in enumerate(zip(batch, samples)):
            true_h = obs["height_mm"][env_id]
            penetration = scene.gel_map_mm - true_h
            if not (penetration > args_cli.contact_threshold).any():
                print(f"[eval] WARNING: {name} sample {index} has no contact, skipped", flush=True)
                continue
            if kind == "sphere":
                true_g = annotate_sphere(cam, center, diameter / 2.0, scene.gel_map_mm)["gradients"]
            else:
                true_g = gradients_from_height(cam, true_h)
            image = obs["image_bgr"][env_id]
            pred_g = predict_gradients(net, image, args_cli.device, scene.background_bgr) - bias
            unchanged = None
            if not args_cli.no_bg_mask:
                unchanged = no_contact_mask(image, scene.background_bgr, args_cli.bg_threshold, device=args_cli.device)
            pred_h = integrate_gradients(
                cam, pred_g, scene.rest_height_mm, no_contact=unchanged, device=args_cli.device
            )
            gel_h = obs["gel_height_mm"][env_id]
            changed = None if unchanged is None else ~unchanged
            pred_contact = contact_mask(pred_h, scene.rest_height_mm, changed)
            metrics = compute_metrics(
                scene, pred_g, pred_h, true_h, true_g, gel_h, pred_contact, obs["touching"][env_id]
            )
            rows.append({"shape": name, "sample": index, "depth_mm": float(penetration.max()), **metrics})
            # surface of the sim: the object where it is below the gel, else the undeformed gel
            sim_surface = np.minimum(true_h, scene.gel_map_mm)
            surfaces.append((env_id, sim_surface, pred_h))

            if args_cli.debug_vis and index < args_cli.vis_per_shape:
                stem = f"{name}_{index:03d}"
                save_figure(
                    debug_dir / f"{stem}.png", cam, stem, image, sim_surface, penetration, gel_h, pred_h, metrics
                )
                save_meshes(debug_dir / stem, cam, sim_surface, pred_h)

        if markers is not None:
            markers.update(surfaces)
            scene.sim.render()
        print(f"[eval] {min(start + scene.num_envs, len(jobs))}/{len(jobs)} indentations", flush=True)

    if not rows:
        raise RuntimeError("No indentation produced contact.")
    with open(out / "metrics.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    def aggregate(selection: list[dict]) -> dict:
        result = {m: float(np.nanmean([r[m] for r in selection])) for m in ["depth_mm", *METRICS]}
        return {"num_samples": len(selection), **result}

    summary = {
        name: aggregate([r for r in rows if r["shape"] == name]) for name in dict.fromkeys(r["shape"] for r in rows)
    }
    spheres = [r for r in rows if r["shape"].startswith("sphere_")]
    if spheres:
        summary["ALL_SPHERES"] = aggregate(spheres)
    summary["ALL"] = aggregate(rows)
    (out / "metrics.json").write_text(json.dumps({"args": vars(args_cli), "metrics": summary}, indent=2, default=str))

    columns = [
        ("object_mae_mm", "obj MAE"),
        ("object_rmse_mm", "obj RMSE"),
        ("object_aligned_rmse_mm", "aligned"),
        ("object_max_depth_error_mm", "depth err"),
        ("object_normal_error_deg", "obj n[deg]"),
        ("conforming_mae_mm", "conf MAE"),
        ("conforming_normal_error_deg", "conf n[deg]"),
        ("ring_mae_mm", "ring MAE"),
        ("ring_normal_error_deg", "ring n[deg]"),
        ("gel_rmse_mm", "gel RMSE"),
        ("gel_normal_error_deg", "gel n[deg]"),
        ("contact_iou", "IoU"),
    ]
    print("\n[eval] mean per shape (heights in mm)")
    print(f"{'shape':<26}{'n':>4}" + "".join(f"{title:>12}" for _, title in columns))
    for name, values in summary.items():
        print(f"{name:<26}{values['num_samples']:>4}" + "".join(f"{values[key]:>12.3f}" for key, _ in columns))
    print(f"\n[eval] DONE: results in {out.resolve()}", flush=True)

    if markers is not None:
        print("[eval] close the Isaac Sim window to exit", flush=True)
        while simulation_app.is_running():
            scene.sim.render()


if __name__ == "__main__":
    try:
        main()
    except Exception:
        print(traceback.format_exc(), flush=True)
        raise
    finally:
        TactileScene.close_active()
        simulation.close()
