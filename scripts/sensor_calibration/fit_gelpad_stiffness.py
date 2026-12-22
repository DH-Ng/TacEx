# Copyright (c) 2022-2026, The TacEx Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
"""Fit the stiffness of the rigid compliant gelpads to ball presses measured on the real GelSight Mini.

The press is simulated in plain Newton (MuJoCo-Warp with the solver settings of the assembly tasks, no Isaac Sim): the
measured force is applied to a ball on a flat rigid pad, and the depth at which it comes to rest is compared with the
measured depth. The stiffness with the smallest depth error wins. See ``docs/reports/gelpad_calibration_guide.md`` for
how to record the data.

Models (``--model``):
  hydroelastic  stiffness ``kh`` of the pad [N/m^3].
  solref        contact time constant of the pad [s] (``task.gelpad_timeconst``).

CSV, one row per press step (image paths relative to the CSV; ``depth_mm = 0`` rows with an image are the references
without contact)::

    press_id,ball_radius_mm,x_mm,y_mm,depth_mm,force_n,image_file

If the images are given, the radius of the imprint is measured in the real images and in Taxim renderings of the
simulated depth with the same detector. ``depth_factor`` is the factor on the simulated depth which would make the
rendered imprint as large as the real one.

For domain randomization every ``press_id`` is also fitted on its own, so give each position and repeat its own id.
``randomize_log_uniform`` is the 10th to 90th percentile of these values, widened by a factor of 1.5 on both sides.

MuJoCo weights the contact stiffness with the mass of the touching bodies, so a fitted value holds for the mass given
with ``--mass``. Use the mass of the part you care about.

Usage (from the TacEx directory)::

    uv run --no-sync python scripts/sensor_calibration/fit_gelpad_stiffness.py presses.csv --model hydroelastic \\
        --rigid_csv rigid_block.csv --mass 0.03
"""

from __future__ import annotations

import argparse
import csv
import functools
import gc
import json
import math
from pathlib import Path

import numpy as np
import warp as wp

import newton
from newton.geometry import HydroelasticSDF
from newton.solvers import SolverMuJoCo

PAD_SIZE = (10.0e-3, 10.0e-3, 4.0e-3)  # flat patch of the gel [m], larger than any imprint of the ball
PART_KH = 1.0e13  # the ball is much stiffer than the gel
DT = 1.0 / 960.0  # physics substep of the assembly tasks
SETTLE_STEPS = 960
RAMP_STEPS = 480  # the force rises slowly, else the light ball bounces
DAMPING = 20.0  # on the slide of the ball [N s/m], against bouncing; the depth at rest does not depend on it
MAX_DEPTH = 3.5e-3  # the ball stops here [m], else it passes through the pad with a too soft value
BATCH = 16  # presses simulated at once, limited by the GPU memory of the contact buffers
RANGES = {"hydroelastic": (1.0e8, 1.0e12), "solref": (2.0e-3, 2.0e-1)}
TAXIM_CALIB = (
    Path(__file__).resolve().parents[2]
    / "source/tacex_assets/tacex_assets/data/Sensors/GelSight_Mini/calibs/taxim/640x480"
)


def read_presses(path: Path, rigid_path: Path | None) -> list[dict]:
    """Rows of the CSV, with the depth corrected by the compliance of the setup measured on a rigid block."""
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        for key in ("ball_radius_mm", "x_mm", "y_mm", "depth_mm", "force_n"):
            row[key] = float(row.get(key) or 0.0)
        image = (row.get("image_file") or "").strip()
        row["image_file"] = path.parent / image if image else None
    if rigid_path:
        with open(rigid_path, newline="") as f:
            rigid = sorted((float(r["force_n"]), float(r["depth_mm"])) for r in csv.DictReader(f))
        forces, depths = zip((0.0, 0.0), *rigid)
        for row in rows:
            if row["force_n"] > max(forces):
                raise ValueError(f"force {row['force_n']} N is above the range of the rigid block data")
            row["depth_mm"] -= float(np.interp(row["force_n"], forces, depths))
    return rows


def _sdf_mesh(mesh: newton.Mesh) -> newton.Mesh:
    mesh.build_sdf(max_resolution=256, narrow_band_range=(-0.005, 0.005), margin=0.001)
    return mesh


def simulate_depths(model_name: str, values: np.ndarray, presses: np.ndarray, mass: float) -> np.ndarray:
    """Depth [mm] at rest for every stiffness value and press ``(ball radius [mm], force [N])``."""
    n, m = len(values), len(presses)
    jobs = [(values[i], presses[j]) for i in range(n) for j in range(m)]
    depths = []
    for k in range(0, len(jobs), BATCH):
        depths.append(_simulate(model_name, jobs[k : k + BATCH], mass))
        gc.collect()  # the contact buffers of the last batch are still on the GPU
    return np.concatenate(depths).reshape(n, m)


@functools.cache
def _pad_mesh() -> newton.Mesh:
    half = [0.5 * s for s in PAD_SIZE]
    return _sdf_mesh(newton.Mesh.create_box(*half, duplicate_vertices=False, compute_inertia=False))


@functools.cache
def _ball_mesh(radius: float) -> newton.Mesh:
    """``radius`` in mm."""
    mesh = newton.Mesh.create_sphere(radius * 1e-3, num_latitudes=64, num_longitudes=64, compute_inertia=False)
    return _sdf_mesh(mesh)


def _simulate(model_name: str, jobs: list, mass: float) -> np.ndarray:
    """Depth [mm] at rest of one world per ``(value, (ball radius [mm], force [N]))``."""
    values = np.array([v for v, _ in jobs])
    presses = np.array([press for _, press in jobs])
    cfg = newton.ModelBuilder.ShapeConfig(density=0.0, margin=0.0, gap=0.001)

    scene = newton.ModelBuilder(gravity=0.0)
    SolverMuJoCo.register_custom_attributes(scene)
    for radius, _force in presses:
        world = newton.ModelBuilder(gravity=0.0)
        SolverMuJoCo.register_custom_attributes(world)
        world.add_shape_mesh(
            -1, xform=wp.transform((0.0, 0.0, -0.5 * PAD_SIZE[2]), wp.quat_identity()), mesh=_pad_mesh(), cfg=cfg
        )
        inertia = 0.4 * mass * (radius * 1e-3) ** 2
        body = world.add_link(mass=mass, inertia=wp.mat33(np.eye(3) * inertia), lock_inertia=True)
        world.add_shape_mesh(body, mesh=_ball_mesh(float(radius)), cfg=cfg)
        # the ball only moves along the pad normal, it starts just touching
        joint = world.add_joint_prismatic(
            parent=-1,
            child=body,
            axis=newton.Axis.Z,
            limit_lower=-MAX_DEPTH,
            target_kd=DAMPING,
            limit_ke=1.0e6,
            limit_kd=1.0e3,
            parent_xform=wp.transform((0.0, 0.0, radius * 1e-3), wp.quat_identity()),
        )
        world.add_articulation([joint])
        scene.add_world(world)
    model = scene.finalize()

    pads = np.arange(len(jobs)) * 2  # shapes of a world: pad, ball
    if model_name == "hydroelastic":
        flags = model.shape_flags.numpy()
        flags |= int(newton.ShapeFlags.HYDROELASTIC)
        model.shape_flags.assign(flags)
        kh = np.full(model.shape_count, PART_KH, dtype=np.float32)
        kh[pads] = values
        model.shape_material_kh.assign(kh)
    else:
        solref = model.mujoco.solref.numpy()
        solref[pads] = np.stack([values, np.ones(len(jobs))], axis=1)
        model.mujoco.solref.assign(solref)
        for array in (model.mujoco.solref_mode, model.mujoco.geom_priority):
            data = array.numpy()
            data[pads] = 1
            array.assign(data)

    hydro = HydroelasticSDF.Config(buffer_fraction=1.0) if model_name == "hydroelastic" else None
    pipeline = newton.CollisionPipeline(
        model, broad_phase="explicit", sdf_hydroelastic_config=hydro, rigid_contact_max=400 * len(jobs)
    )
    solver = SolverMuJoCo(
        model,
        solver="newton",
        integrator="implicitfast",
        cone="pyramidal",
        impratio=1.0,
        use_mujoco_contacts=False,
        njmax=4000,
        nconmax=1000,
    )
    state, next_state = model.state(), model.state()
    control, contacts = model.control(), pipeline.contacts()
    force = (-presses[:, 1]).astype(np.float32)
    newton.eval_fk(model, model.joint_q, model.joint_qd, state)
    for step in range(SETTLE_STEPS):
        control.joint_f.assign(force * min(1.0, (step + 1) / RAMP_STEPS))
        state.clear_forces()
        pipeline.collide(state, contacts)
        solver.step(state, next_state, control, contacts, DT)
        state, next_state = next_state, state
        newton.eval_ik(model, state, state.joint_q, state.joint_qd)
    depth = -state.joint_q.numpy() * 1e3
    speed = np.abs(state.joint_qd.numpy()).max()
    if int(contacts.rigid_contact_count.numpy()[0]) >= contacts.rigid_contact_max:
        raise RuntimeError("contact buffer full, contacts were dropped")
    if speed > 2e-3:
        print(f"[WARN] not all balls at rest, up to {speed * 1e3:.1f} mm/s")
    return depth


def _best(grid: np.ndarray, errors: np.ndarray) -> float:
    """Value of the smallest error, refined by a parabola over the logarithm of the grid."""
    i = int(errors.argmin())
    if i in (0, len(grid) - 1):
        print(f"[WARN] best value {grid[i]:.3g} is at the end of the searched range")
        return float(grid[i])
    left, mid, right = errors[i - 1 : i + 2]
    offset = 0.5 * (left - right) / max(left - 2.0 * mid + right, 1e-12)
    step = math.log10(grid[1] / grid[0])
    return float(10 ** (math.log10(grid[i]) + offset * step))


def fit(model_name: str, rows: list[dict], mass: float) -> dict:
    """The value with the smallest depth error over all rows, and one for every ``press_id``.

    A coarse logarithmic grid over the whole range is followed by a fine one around the values of the single presses.
    """
    loaded = [r for r in rows if r["force_n"] > 0.0 and r["depth_mm"] > 0.0]
    if not loaded:
        raise ValueError("no rows with force and depth above 0")
    presses = np.array([(r["ball_radius_mm"], r["force_n"]) for r in loaded])
    unique, index = np.unique(presses.round(3), axis=0, return_inverse=True)
    measured = np.array([r["depth_mm"] for r in loaded])
    ids = np.array([str(r.get("press_id") or "") for r in loaded])
    groups = {key: ids == key for key in dict.fromkeys(ids)}

    def errors_of(grid):
        depth = simulate_depths(model_name, grid, unique, mass)[:, index.ravel()]
        squared = (depth - measured) ** 2
        return depth, {key: np.sqrt(squared[:, mask].mean(axis=1)) for key, mask in groups.items()}, squared

    coarse = np.logspace(*np.log10(RANGES[model_name]), 9)
    _, per_group, _ = errors_of(coarse)
    found = [coarse[e.argmin()] for e in per_group.values()]
    step = coarse[1] / coarse[0]
    fine = np.logspace(math.log10(min(found) / step), math.log10(max(found) * step), 17)
    depth, per_group, squared = errors_of(fine)
    total = np.sqrt(squared.mean(axis=1))
    best = int(total.argmin())
    return {
        "value": float(fine[best]),
        "per_press": {key: _best(fine, e) for key, e in per_group.items()},
        "rmse_mm": float(total[best]),
        "rows": [dict(r, sim_depth_mm=float(d)) for r, d in zip(loaded, depth[best])],
    }


# MARK: imprints


def find_imprint(image: np.ndarray, reference: np.ndarray, mm_per_px: float, threshold: float):
    """Radius [mm] (of a circle with the same area) and centre [px] of the largest changed region, or None."""
    import cv2

    diff = cv2.GaussianBlur(cv2.absdiff(image, reference).max(axis=2), (0, 0), 3)
    mask = (diff > threshold).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea)
    moments = cv2.moments(contour)
    if moments["m00"] < 50:
        return None
    centre = (moments["m10"] / moments["m00"], moments["m01"] / moments["m00"])
    return math.sqrt(cv2.contourArea(contour) / math.pi) * mm_per_px, centre


class Renderer:
    """Taxim image of a ball pressed into the gel."""

    def __init__(self):
        import torch

        from tacex.simulation_approaches.gpu_taxim.sim.taxim_torch import TaximTorch

        self.torch = torch
        self.taxim = TaximTorch(calib_folder=TAXIM_CALIB, device="cpu")
        self.pixmm = self.taxim.sensor_params.pixmm
        self.reference = self._render(torch.zeros(480, 640), 0.0)

    def _render(self, height_map, depth: float) -> np.ndarray:
        image = self.taxim.render(height_map[None], with_shadow=False, press_depth=self.torch.tensor([depth]))
        image = image[0].movedim(0, -1) if image.shape[1] == 3 else image[0]
        image = image.numpy()
        return np.ascontiguousarray((image * (255 if image.max() <= 1.5 else 1)).clip(0, 255).astype(np.uint8))

    def ball(self, radius: float, depth: float, centre: tuple[float, float]) -> np.ndarray:
        """``centre`` of the ball [px] in the 640x480 image, ``radius`` and ``depth`` [mm]."""
        torch = self.torch
        ys, xs = torch.meshgrid(torch.arange(480.0), torch.arange(640.0), indexing="ij")
        r2 = ((xs - centre[0]) ** 2 + (ys - centre[1]) ** 2) * self.pixmm**2
        surface = radius - torch.sqrt((radius**2 - r2).clamp(min=0.0))  # height above the lowest point of the ball
        return self._render(surface - depth, depth)


def compare_imprints(rows: list[dict], all_rows: list[dict], pixmm: float | None, threshold: float, out: Path):
    """Measures the imprints in the real and the rendered images, and saves them next to each other."""
    import cv2

    renderer = Renderer()
    references = [r["image_file"] for r in all_rows if r["image_file"] and r["depth_mm"] <= 0.0]
    if not references:
        print("[WARN] no reference image (a row with depth_mm = 0), imprints are not compared")
        return None
    reference = cv2.resize(cv2.imread(str(references[0])), (640, 480))
    width = cv2.imread(str(references[0])).shape[1]
    mm_per_px = pixmm * width / 640 if pixmm else renderer.pixmm
    sim_reference = cv2.cvtColor(renderer.reference, cv2.COLOR_RGB2BGR)

    tables: dict[float, tuple[np.ndarray, np.ndarray]] = {}
    factors, panels, radii = [], [], []
    for row in rows:
        if not row["image_file"]:
            continue
        image = cv2.imread(str(row["image_file"]))
        if image is None:
            raise FileNotFoundError(row["image_file"])
        image = cv2.resize(image, (640, 480))
        real = find_imprint(image, reference, mm_per_px, threshold)
        if real is None:
            continue
        radius = row["ball_radius_mm"]
        sim_image = cv2.cvtColor(renderer.ball(radius, row["sim_depth_mm"], real[1]), cv2.COLOR_RGB2BGR)
        sim = find_imprint(sim_image, sim_reference, renderer.pixmm, threshold)
        if radius not in tables:  # imprint radius against depth of the renderer
            depths = np.linspace(0.05, min(3.0, radius), 30)
            sizes = []
            for depth in depths:
                found = find_imprint(
                    cv2.cvtColor(renderer.ball(radius, float(depth), (320, 240)), cv2.COLOR_RGB2BGR),
                    sim_reference,
                    renderer.pixmm,
                    threshold,
                )
                sizes.append(found[0] if found else 0.0)
            tables[radius] = (np.maximum.accumulate(sizes), depths)
        matching = float(np.interp(real[0], *tables[radius]))
        factors.append(matching / row["sim_depth_mm"])
        radii.append((real[0], sim[0] if sim else 0.0))
        panel = np.hstack([image, sim_image])
        text = f"F={row['force_n']:.1f}N  depth real {row['depth_mm']:.2f} sim {row['sim_depth_mm']:.2f} mm"
        cv2.putText(panel, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        panels.append(cv2.resize(panel, (640, 240)))
    if not factors:
        print("[WARN] no imprint found, try a lower --diff_threshold")
        return None
    cv2.imwrite(str(out / "imprints_real_vs_sim.png"), np.vstack(panels[:: max(1, len(panels) // 12)]))
    real_radius, sim_radius = np.median(np.array(radii), axis=0)
    return {
        "real_radius_mm": float(real_radius),
        "sim_radius_mm": float(sim_radius),
        "depth_factor": float(np.median(factors)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("csv", type=Path, help="Ball presses measured on the real sensor.")
    parser.add_argument("--model", choices=list(RANGES), default="hydroelastic")
    parser.add_argument("--rigid_csv", type=Path, help="force_n,depth_mm measured on a rigid block, is subtracted.")
    parser.add_argument("--mass", type=float, default=0.03, help="Mass of the simulated ball [kg], see above.")
    parser.add_argument("--pixmm", type=float, help="mm per pixel of the real images at 640 px width.")
    parser.add_argument("--diff_threshold", type=float, default=8.0, help="Grey levels of change which are contact.")
    parser.add_argument("--out", type=Path, default=Path("logs/gelpad_fit"))
    args = parser.parse_args()

    rows = read_presses(args.csv, args.rigid_csv)
    result = fit(args.model, rows, args.mass)
    args.out.mkdir(parents=True, exist_ok=True)
    name = "kh" if args.model == "hydroelastic" else "gelpad_timeconst"
    values = np.array(list(result["per_press"].values()))
    spread = np.percentile(values, [10, 90])
    summary = {"model": args.model, name: result["value"], "mass_kg": args.mass, "depth_rmse_mm": result["rmse_mm"]}
    summary["per_press"] = result["per_press"]
    summary["p10_p90"] = spread.tolist()
    # the margin covers what was not measured: other gels, temperature, ageing
    summary["randomize_log_uniform"] = [float(spread[0]) / 1.5, float(spread[1]) * 1.5]
    if len(values) < 5:
        print(f"[WARN] only {len(values)} presses, too few for a range: record more positions and repeats")
    if any(r["image_file"] for r in result["rows"]):
        imprint = compare_imprints(result["rows"], rows, args.pixmm, args.diff_threshold, args.out)
        summary.update(imprint or {})

    with open(args.out / "presses_fitted.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(result["rows"][0]))
        writer.writeheader()
        writer.writerows(result["rows"])
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2))

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    for key, label, marker in (("depth_mm", "measured", "o"), ("sim_depth_mm", "sim", "x")):
        plt.plot([r[key] for r in result["rows"]], [r["force_n"] for r in result["rows"]], marker, label=label)
    plt.xlabel("depth [mm]")
    plt.ylabel("force [N]")
    plt.title(f"{args.model}: {name} = {result['value']:.3g}")
    plt.legend()
    plt.savefig(args.out / "force_depth.png", dpi=150)
    print(f"RESULT {json.dumps(summary)}\n[INFO] written to {args.out.resolve()}")


if __name__ == "__main__":
    main()
