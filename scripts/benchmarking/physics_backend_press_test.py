"""Press test: how deep does the GelSight gripper squeeze a rigid block on PhysX vs. Newton?

Scene: the Franka + GelSight Mini gripper of the reach task (rigid gelpads), arm held still, one static block between
the gelpads. The block is as wide as the gap between the gelpad faces when each finger is at ``--contact_pos`` (20 mm),
so contact starts there. The finger position target is ramped down in steps and held for ``--hold_steps`` env steps.
Per step we record the finger position and the commanded drive force (``stiffness * (pos - target)``; not a measured
contact force).

Penetration = ``contact_pos - finger_pos`` per side. The gelpads are rigid here, so with PhysX the fingers stop at the
plate collider (about 2.5 mm past first contact) no matter how hard the drive pushes. How much deeper a backend goes
is its solver compliance, the number that matters when the same policy is trained on one backend and run on another.

Slip test (``--tests slip``): same grip, but the block is dynamic (0.5 kg, gravity off) and a downward force is ramped
from 0 to 600 N on it, with the fingers pressing at two normal forces. The block displacement is measured relative to
the gelpads (the held arm flexes under load, so the displacement relative to the world would just follow the hand).
Slip onset = load at which the block has moved 1 mm relative to the pads, ``mu_eff = onset / (2 * N)`` with ``N`` the
commanded drive force per finger. This exposes differences in the friction model (material values, solver softness).

Backends (``--backends``):

- ``physx``: the task default.
- ``newton``: Newton MJWarp with the reach preset of Isaac Lab (2 substeps).
- ``newton_factory``: Newton MJWarp with the Factory settings of Isaac Lab (solver ``newton``, 16 substeps; collision
  budget reduced because only one env runs).
- ``newton_elliptic``: ``newton_factory`` with an elliptic friction cone and ``impratio`` 10. With the pyramidal cone and
  ``impratio`` 1 the friction constraints are so soft that the block slips at a few newtons; this setting fixes that.

The block gets an explicit friction (``--block_friction``, default 5) on all backends, because Newton ignores the global
physics material of the task.

Watch it live (Isaac Sim window, first backend and test only, loops until the window is closed, writes no results; the
printed values are the same as in the tables):
    uv run --extra isaacsim python scripts/benchmarking/physics_backend_press_test.py --debug_vis \
        --backends newton_elliptic --tests slip

Every backend runs in a fresh Isaac Sim process (``--worker``). A first process measures the gelpad geometry (pad
positions, inward face offset along the grip axis) to size and place the block.

Usage (from the TacEx directory):
    uv run --extra isaacsim python scripts/benchmarking/physics_backend_press_test.py
    uv run --extra isaacsim python scripts/benchmarking/physics_backend_press_test.py --backends physx newton_factory

Results: ``scripts/benchmarking/logs/physics_backend_press_test/<timestamp>/`` (results.json, summary.md, press.png,
slip.json).
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

TASK = "TacEx-Reach-Franka-Direct-v0"
BACKENDS = ("physx", "newton", "newton_factory", "newton_elliptic")
FINGER_STIFFNESS = 2000.0  # N/m, panda_hand actuator of the gripper asset
TARGETS_MM = (40, 30, 25, 20, 17.5, 15, 12.5, 10, 7.5, 5, 2.5, 0)
BLOCK_XZ = 0.06  # block extent perpendicular to the grip axis (m)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--backends", nargs="+", default=list(BACKENDS), choices=BACKENDS)
    p.add_argument("--contact_pos", type=float, default=0.02, help="Finger position (m) where the pads touch the block.")
    p.add_argument("--hold_steps", type=int, default=60, help="Env steps per target; the last 20 are averaged.")
    p.add_argument("--block_friction", type=float, default=5.0, help="Friction of the block (static = dynamic), all backends.")
    p.add_argument("--out_dir", type=str, default=None)
    p.add_argument("--debug_vis", action="store_true", help="Open the Isaac Sim window and loop the first backend/test.")
    p.add_argument("--tests", nargs="+", default=["press", "slip"], choices=("press", "slip"))
    p.add_argument("--worker", choices=("measure", "press", "slip"), default=None, help="Internal: run one Isaac Sim process.")
    p.add_argument("--backend", choices=BACKENDS, default="physx", help="Internal.")
    p.add_argument("--geom_file", type=str, default=None, help="Internal.")
    p.add_argument("--result_file", type=str, default=None, help="Internal.")
    return p


def physics_cfg(backend: str, num_envs: int = 1):
    """Physics config of a backend; None keeps the task default (PhysX). ``num_envs`` scales the contact budget."""
    if backend == "physx":
        return None
    from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg, NewtonCollisionPipelineCfg

    if backend == "newton":
        return NewtonCfg(
            solver_cfg=MJWarpSolverCfg(
                njmax=100, nconmax=20, cone="pyramidal", integrator="implicitfast", impratio=1, update_data_interval=2
            ),
            num_substeps=2,
            debug_mode=False,
            use_cuda_graph=True,
        )
    elliptic = backend == "newton_elliptic"  # elliptic friction cone + stiffer friction (impratio), as in the Shadow hand
    return NewtonCfg(
        solver_cfg=MJWarpSolverCfg(
            solver="newton",
            integrator="implicitfast",
            njmax=1500,
            nconmax=400,
            impratio=10.0 if elliptic else 1.0,
            cone="elliptic" if elliptic else "pyramidal",
            update_data_interval=2,
            ls_parallel=False,
            use_mujoco_contacts=False,
        ),
        collision_cfg=NewtonCollisionPipelineCfg(broad_phase="sap", max_triangle_pairs=2_000_000, rigid_contact_max=max(200_000, 2000 * num_envs)),
        num_substeps=16,
        debug_mode=False,
        use_cuda_graph=True,
    )


##
# Workers (run inside Isaac Sim)
##


def app_running() -> bool:
    import omni.kit.app

    return omni.kit.app.get_app().is_running()


def set_camera(env, center):
    """Put the viewport camera next to the gripper."""
    try:
        env.unwrapped.sim.set_camera_view(
            eye=(center[0] + 0.45, center[1] - 0.40, center[2] + 0.20), target=tuple(center)
        )
    except Exception as exc:  # the camera is a convenience only
        print(f"[WARN] could not set the viewport camera: {exc}")


def block_material(args):
    import isaaclab.sim as sim_utils

    # explicit friction: Newton ignores the global physics material of the task (static/dynamic friction 5)
    return sim_utils.RigidBodyMaterialCfg(static_friction=args.block_friction, dynamic_friction=args.block_friction)


def worker_measure(args):
    """Pad poses at the open gripper and the inward face offset of the pad colliders along the grip axis."""
    import numpy as np
    import torch

    import gymnasium as gym
    import omni.usd
    from pxr import Usd, UsdGeom

    import isaaclab.utils.math as math_utils
    from isaaclab_tasks.utils.parse_cfg import parse_env_cfg

    import tacex_tasks  # noqa: F401

    cfg = parse_env_cfg(TASK, device="cuda:0", num_envs=1)
    env = gym.make(TASK, cfg=cfg)
    env.reset()
    e, robot = env.unwrapped, env.unwrapped._robot

    def pose(name):
        i = robot.body_names.index(name)
        return robot.data.body_pos_w.torch[0, i].cpu().numpy(), robot.data.body_quat_w.torch[0, i].cpu().numpy()

    # open gripper, let the fingers settle
    jp = robot.data.default_joint_pos.torch.clone()
    robot.write_joint_position_to_sim_index(position=jp)
    robot.set_joint_position_target_index(target=jp)
    for _ in range(10):
        e.sim.step(render=False)
        e.scene.update(dt=e.physics_dt)
    pad_l, q_l = pose("gsmini_gelpad_left")
    pad_r, q_r = pose("gsmini_gelpad_right")
    u = (pad_r - pad_l) / np.linalg.norm(pad_r - pad_l)  # grip axis, left -> right

    stage = omni.usd.get_context().get_stage()
    faces = {}
    for side, q, sign in (("left", q_l, +1.0), ("right", q_r, -1.0)):
        body = stage.GetPrimAtPath(f"/World/envs/env_0/Robot/gsmini_gelpad_{side}")
        mesh = next(p for p in Usd.PrimRange(body) if p.IsA(UsdGeom.Mesh))
        pts = np.array(UsdGeom.Mesh(mesh).GetPointsAttr().Get(), dtype=float)
        xf = np.array(UsdGeom.XformCache().ComputeRelativeTransform(mesh, body)[0]).T
        pts_body = pts @ xf[:3, :3].T + xf[:3, 3]
        rot = math_utils.matrix_from_quat(torch.tensor(q)[None]).numpy()[0]
        faces[side] = float(((pts_body @ rot.T) @ (sign * u)).max())  # inward-most vertex from the body origin
    geom = {
        "open_pos": float(robot.data.default_joint_pos.torch[0, -1]),
        "pad_dist": float(np.linalg.norm(pad_r - pad_l)),
        "face_left": faces["left"],
        "face_right": faces["right"],
        "center": ((pad_l + pad_r) / 2).tolist(),
        "u": u.tolist(),
    }
    Path(args.geom_file).write_text(json.dumps(geom, indent=1))
    print("GEOM", json.dumps(geom))


def worker_press(args):
    import numpy as np
    import torch

    import gymnasium as gym

    import isaaclab.sim as sim_utils
    from isaaclab.assets import AssetBaseCfg
    from isaaclab_tasks.utils.parse_cfg import parse_env_cfg

    import tacex_tasks  # noqa: F401

    g = json.loads(Path(args.geom_file).read_text())
    u = np.array(g["u"])
    # gap between the pad faces with both fingers at contact_pos (the pads move 1:1 with the finger position)
    gap = g["pad_dist"] - g["face_left"] - g["face_right"] - 2 * (g["open_pos"] - args.contact_pos)
    axis = np.cross([0.0, 1.0, 0.0], u)
    sin = np.linalg.norm(axis)
    angle = np.arctan2(sin, u[1])
    quat = [*(axis / sin * np.sin(angle / 2)), np.cos(angle / 2)] if sin > 1e-9 else [0.0, 0.0, 0.0, 1.0]  # xyzw

    cfg = parse_env_cfg(TASK, device="cuda:0", num_envs=1)
    cfg.episode_length_s = 1000.0  # no resets during the ramp
    cfg.scene.block = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Block",
        spawn=sim_utils.CuboidCfg(
            size=(BLOCK_XZ, float(gap), BLOCK_XZ),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            physics_material=block_material(args),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.2, 0.4, 0.9)),
        ),
        init_state=AssetBaseCfg.InitialStateCfg(pos=tuple(g["center"]), rot=tuple(quat)),
    )
    physics = physics_cfg(args.backend)
    if physics is not None:
        cfg.sim.physics = physics

    env = gym.make(TASK, cfg=cfg)
    env.reset()
    e, robot = env.unwrapped, env.unwrapped._robot
    target = {"v": g["open_pos"]}

    def hold_arm_and_drive_fingers():
        t = robot.data.default_joint_pos.torch.clone()
        t[:, -2:] = target["v"]
        robot.set_joint_position_target_index(target=t)

    e._apply_action = hold_arm_and_drive_fingers  # replaces the IK step: arm stays at its default pose

    def sweep():
        rows = []
        for tgt_mm in TARGETS_MM:
            target["v"] = tgt_mm * 1e-3
            hist = []
            for i in range(args.hold_steps):
                env.step(torch.zeros(1, 6, device="cuda:0"))
                if i >= args.hold_steps - 20:
                    hist.append(robot.data.joint_pos.torch[0, -2:].cpu().numpy())
            h = np.array(hist)
            pos = float(h.mean())
            row = {
                "target_mm": tgt_mm,
                "pos_mm": pos * 1e3,
                "left_right_diff_mm": float(abs(h.mean(0)[0] - h.mean(0)[1]) * 1e3),
                "jitter_mm": float(h.std(0).max() * 1e3),
                "drive_force_N": FINGER_STIFFNESS * (pos - target["v"]),
                "penetration_mm": max(0.0, args.contact_pos - pos) * 1e3,
            }
            rows.append(row)
            if args.debug_vis:
                print(
                    f"[press/{args.backend}] finger target {tgt_mm:5.1f} mm -> finger {row['pos_mm']:5.2f} mm, "
                    f"drive force {row['drive_force_N']:5.1f} N, penetration {row['penetration_mm']:4.2f} mm"
                )
        return rows

    set_camera(env, g["center"])
    rows = sweep()
    if args.debug_vis:
        while app_running():  # repeat the ramp until the window is closed
            sweep()
        return
    Path(args.result_file).write_text(json.dumps({"backend": args.backend, "block_width_mm": gap * 1e3, "rows": rows}))


def worker_slip(args):
    import numpy as np
    import torch

    import gymnasium as gym

    import isaaclab.sim as sim_utils
    from isaaclab.assets import RigidObjectCfg
    from isaaclab_tasks.utils.parse_cfg import parse_env_cfg

    import tacex_tasks  # noqa: F401

    g = json.loads(Path(args.geom_file).read_text())
    u = np.array(g["u"])
    gap = g["pad_dist"] - g["face_left"] - g["face_right"] - 2 * (g["open_pos"] - args.contact_pos)
    axis = np.cross([0.0, 1.0, 0.0], u)
    sin = np.linalg.norm(axis)
    angle = np.arctan2(sin, u[1])
    quat = [*(axis / sin * np.sin(angle / 2)), np.cos(angle / 2)] if sin > 1e-9 else [0.0, 0.0, 0.0, 1.0]  # xyzw

    cfg = parse_env_cfg(TASK, device="cuda:0", num_envs=1)
    cfg.episode_length_s = 1000.0
    cfg.scene.block = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Block",
        spawn=sim_utils.CuboidCfg(
            size=(BLOCK_XZ, float(gap), BLOCK_XZ),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            mass_props=sim_utils.MassPropertiesCfg(mass=0.5),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=True),  # the ramped force is the only load
            physics_material=block_material(args),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.2, 0.4, 0.9)),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=tuple(g["center"]), rot=tuple(quat)),
    )
    physics = physics_cfg(args.backend)
    if physics is not None:
        cfg.sim.physics = physics
    env = gym.make(TASK, cfg=cfg)
    e, robot, block = env.unwrapped, env.unwrapped._robot, env.unwrapped.scene["block"]
    target = {"v": 0.0}

    def hold_arm_and_drive_fingers():
        t = robot.data.default_joint_pos.torch.clone()
        t[:, -2:] = target["v"]
        robot.set_joint_position_target_index(target=t)

    e._apply_action = hold_arm_and_drive_fingers
    il, ir = robot.body_names.index("gsmini_gelpad_left"), robot.body_names.index("gsmini_gelpad_right")

    def rel_z():  # block height relative to the pads (m)
        pads = 0.5 * (robot.data.body_pos_w.torch[0, il, 2] + robot.data.body_pos_w.torch[0, ir, 2])
        return (block.data.root_pos_w.torch[0, 2] - pads).item()

    f_max, steps = 600.0, 600

    def run_level(tgt_mm):  # finger target -> normal force
        env.reset()
        target["v"] = tgt_mm * 1e-3
        block.write_root_pose_to_sim_index(root_pose=torch.tensor([[*g["center"], *quat]], device="cuda:0", dtype=torch.float32))
        block.write_root_velocity_to_sim_index(root_velocity=torch.zeros(1, 6, device="cuda:0"))
        jp = robot.data.joint_pos.torch.clone()
        jp[:, -2:] = args.contact_pos
        robot.write_joint_position_to_sim_index(position=jp)
        robot.set_joint_position_target_index(target=jp)
        for _ in range(args.hold_steps):
            env.step(torch.zeros(1, 6, device="cuda:0"))
        pos = robot.data.joint_pos.torch[0, -2:].mean().item()
        normal = FINGER_STIFFNESS * (pos - target["v"])
        z0 = rel_z()
        loads, dz = [], []
        for i in range(steps):
            load = f_max * i / (steps - 1)
            force = torch.tensor([[[0.0, 0.0, -load]]], device="cuda:0")
            block.permanent_wrench_composer.set_forces_and_torques_index(forces=force, is_global=True)
            env.step(torch.zeros(1, 6, device="cuda:0"))
            loads.append(load)
            dz.append((rel_z() - z0) * 1e3)
            if args.debug_vis and i % 30 == 0:
                print(
                    f"[slip/{args.backend}] normal {normal:5.1f} N/finger, load {load:5.1f} N, "
                    f"block moved {dz[-1]:7.2f} mm relative to the pads"
                )
            if args.debug_vis and not app_running():
                break
        loads, dz = np.array(loads), np.array(dz)
        hit = np.nonzero(np.abs(dz) > 1.0)[0]
        onset = float(loads[hit[0]]) if len(hit) else None
        return {
            "target_mm": tgt_mm,
            "normal_force_N_per_finger": normal,
            "slip_onset_load_N": onset,
            "mu_eff": onset / (2 * normal) if onset is not None and normal > 1e-3 else None,
            "displacement_at_half_onset_mm": float(dz[np.searchsorted(loads, 0.5 * (onset or f_max))]),
        }

    set_camera(env, g["center"])
    if args.debug_vis:
        while app_running():  # repeat both force levels until the window is closed
            for tgt_mm in (0.0, 10.0):
                if app_running():
                    print(f"[slip/{args.backend}] result: {run_level(tgt_mm)}")
        return
    results = [run_level(tgt_mm) for tgt_mm in (0.0, 10.0)]
    Path(args.result_file).write_text(json.dumps({"backend": args.backend, "rows": results}))


##
# Orchestrator (plain python)
##


def run_worker(argv_extra: list[str], log: Path | None, viz: str = "none"):
    cmd = [sys.executable, __file__, "--viz", viz, *argv_extra]
    env = {**os.environ, "OMNI_KIT_ACCEPT_EULA": "YES"}
    if log is None:  # live: output to the terminal, no timeout (runs until the window is closed)
        subprocess.run(cmd, env=env)
        return
    with open(log, "w") as f:
        proc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, env=env, timeout=900)
    if proc.returncode != 0:
        raise RuntimeError(f"worker failed ({proc.returncode}), see {log}")


def write_report(out: Path, results: dict, slip: dict, args):
    (out / "results.json").write_text(json.dumps(results, indent=1))
    (out / "slip.json").write_text(json.dumps(slip, indent=1))
    lines = []
    if results:
        lines += press_table(out, results, args)
    if slip:
        lines += ["", "## Slip test", "",
                  "Load at which the block moved 1 mm relative to the pads, with the fingers pressing at two target "
                  "positions. mu_eff = onset / (2 * commanded normal force per finger).", "",
                  "| backend | finger target (mm) | normal force (N/finger) | slip onset load (N) | mu_eff |", "|---|---|---|---|---|"]
        for b, res in slip.items():
            for r in res["rows"]:
                onset = "no slip" if r["slip_onset_load_N"] is None else f"{r['slip_onset_load_N']:.0f}"
                mu = "-" if r["mu_eff"] is None else f"{r['mu_eff']:.2f}"
                lines.append(f"| {b} | {r['target_mm']:.0f} | {r['normal_force_N_per_finger']:.1f} | {onset} | {mu} |")
    (out / "summary.md").write_text("\n".join(lines) + "\n")


def press_table(out: Path, results: dict, args):
    backends = list(results)
    first = results[backends[0]]["rows"]
    lines = [
        "# Press test: PhysX vs. Newton",
        "",
        f"Block width {results[backends[0]]['block_width_mm']:.2f} mm, contact at finger position "
        f"{args.contact_pos * 1e3:.1f} mm. Penetration = distance each finger moves past first contact. Force = commanded "
        f"drive force (stiffness {FINGER_STIFFNESS:.0f} N/m), not a measured contact force.",
        "",
        "| target (mm) | " + " | ".join(f"{b}: pos mm / force N / pen mm" for b in backends) + " |",
        "|---|" + "---|" * len(backends),
    ]
    for i, row in enumerate(first):
        cells = []
        for b in backends:
            r = results[b]["rows"][i]
            cells.append(f"{r['pos_mm']:.2f} / {r['drive_force_N']:.1f} / {r['penetration_mm']:.2f}")
        lines.append(f"| {row['target_mm']} | " + " | ".join(cells) + " |")
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(6, 4))
        for b in backends:
            rows = results[b]["rows"]
            ax.plot([r["drive_force_N"] for r in rows], [r["penetration_mm"] for r in rows], marker="o", label=b)
        ax.set_xlabel("commanded drive force per finger (N)")
        ax.set_ylabel("penetration per side (mm)")
        ax.legend()
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(out / "press.png", dpi=150)
    except ImportError:
        pass
    return lines


def main():
    parser = parse_args()
    # the Isaac Sim workers also need the simulation launcher arguments (--viz, ...)
    if "--worker" in sys.argv:
        from isaaclab.app import add_launcher_args, launch_simulation

        add_launcher_args(parser)
        args = parser.parse_args()
        simulation = contextlib.ExitStack()
        simulation.enter_context(launch_simulation(None, args))
        try:
            {"measure": worker_measure, "press": worker_press, "slip": worker_slip}[args.worker](args)
        finally:
            simulation.close()
        return

    args = parser.parse_args()
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = Path(args.out_dir) if args.out_dir else Path(__file__).parent / "logs" / "physics_backend_press_test" / stamp
    out.mkdir(parents=True, exist_ok=True)
    geom = out / "geom.json"
    print(f"[INFO] measuring gelpad geometry -> {geom}")
    run_worker(["--worker", "measure", "--geom_file", str(geom)], out / "measure.log")
    if args.debug_vis:  # watch the first backend and test live, no results
        backend, test = args.backends[0], args.tests[0]
        print(f"[INFO] live view: {test} test on {backend}; close the Isaac Sim window to stop")
        run_worker(
            ["--worker", test, "--backend", backend, "--geom_file", str(geom), "--contact_pos", str(args.contact_pos),
             "--hold_steps", str(args.hold_steps), "--block_friction", str(args.block_friction), "--debug_vis"],
            None, viz="kit",
        )
        return
    results, slip = {}, {}
    for backend in args.backends:
        common = ["--backend", backend, "--geom_file", str(geom), "--contact_pos", str(args.contact_pos),
                  "--hold_steps", str(args.hold_steps), "--block_friction", str(args.block_friction)]
        for test, store in (("press", results), ("slip", slip)):
            if test not in args.tests:
                continue
            res_file = out / f"{test}_{backend}.json"
            print(f"[INFO] {test} test: {backend}")
            run_worker(["--worker", test, "--result_file", str(res_file), *common], out / f"{test}_{backend}.log")
            store[backend] = json.loads(res_file.read_text())
    write_report(out, results, slip, args)
    print(f"[INFO] results in {out}")
    print((out / "summary.md").read_text())


if __name__ == "__main__":
    main()
