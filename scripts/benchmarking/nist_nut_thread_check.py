"""Does the nut still thread on the bolt? Passive threading test on the NIST Factory env (``IsaacContrib-Factory-Franka``).

No policy is needed: after a reset the nut is placed at the start of the thread (assembly fraction ``--start_fraction``,
0 = fully screwed, 1 = at the bolt tip) and a constant wrench is applied to it: a force along the bolt axis towards the
assembled pose plus a torque about the bolt axis (both signs are tried, only one is the tightening direction). The robot
gets zero actions, so it only stays out of the way. The env's own ``progress_context`` termination provides the measure:
the nut height above its assembled pose (``z_distance``). If the nut follows the thread, ``z_distance`` goes to ~0 and the
env reports success.

Backends: ``physx``, ``newton_factory`` (Factory preset as is) and ``newton_elliptic`` (the same with an elliptic friction
cone and ``impratio`` 10). Each runs in a fresh Isaac Sim process.

Usage (from the TacEx directory):
    uv run --extra isaacsim python scripts/benchmarking/nist_nut_thread_check.py
    uv run --extra isaacsim python scripts/benchmarking/nist_nut_thread_check.py --torque 1.0 --force 10

Results: ``scripts/benchmarking/logs/nist_nut_thread_check/<timestamp>/`` (results.json, summary.md).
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

TASK = "IsaacContrib-Factory-Franka"
BACKENDS = ("physx", "newton_factory", "newton_elliptic")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--backends", nargs="+", default=list(BACKENDS), choices=BACKENDS)
    p.add_argument("--assembly", type=str, default="nut_thread_m16")
    p.add_argument("--num_envs", type=int, default=16)
    p.add_argument("--steps", type=int, default=150, help="Env steps (0.04 s each) per torque sign.")
    p.add_argument("--start_fraction", type=float, default=0.9, help="Assembly fraction to start from (1 = bolt tip).")
    p.add_argument("--force", type=float, default=5.0, help="Force along the bolt axis towards the assembled pose [N].")
    p.add_argument("--torque", type=float, default=0.5, help="Torque about the bolt axis [N m].")
    p.add_argument("--stack_log2", type=int, default=30, help="PhysX only: gpu_collision_stack_size = 2**N.")
    p.add_argument("--out_dir", type=str, default=None)
    p.add_argument("--worker", action="store_true", help="Internal.")
    p.add_argument("--backend", choices=BACKENDS, default="physx", help="Internal.")
    p.add_argument("--result_file", type=str, default=None, help="Internal.")
    return p


def worker(args):
    import torch

    import gymnasium as gym

    import isaaclab.utils.math as math_utils
    import isaaclab_tasks  # noqa: F401
    import isaaclab_tasks.contrib.nist.config  # noqa: F401
    from isaaclab_tasks.utils.hydra import resolve_task_config

    physics = "physx" if args.backend == "physx" else "newton_mjwarp"
    env_cfg, _ = resolve_task_config(TASK, "rsl_rl_cfg_entry_point", overrides=[f"presets={args.assembly}", f"physics={physics}"])
    env_cfg.scene.num_envs = args.num_envs
    if args.backend == "physx":
        phys = env_cfg.sim.physics
        phys = getattr(phys, "isaacsim_physx", None) or phys
        phys.gpu_collision_stack_size = 2**args.stack_log2
    elif args.backend == "newton_elliptic":
        env_cfg.sim.physics.solver_cfg.cone = "elliptic"
        env_cfg.sim.physics.solver_cfg.impratio = 10.0

    env = gym.make(TASK, cfg=env_cfg)
    e = env.unwrapped
    dev = e.device
    n = args.num_envs
    env.reset()
    ctx = e.termination_manager.get_term_cfg("progress_context").func
    held, fixed = ctx.held_asset, ctx.fixed_asset
    action_dim = e.action_manager.total_action_dim
    zero = torch.zeros(n, action_dim, device=dev)
    all_ids = torch.arange(n, device=dev)

    def place_nut(fraction: float):
        pos_off, quat_off = ctx.profile.sample((fraction, fraction), n, dev)
        pos, quat = math_utils.combine_frame_transforms(
            fixed.data.root_pos_w.torch, fixed.data.root_quat_w.torch, pos_off, quat_off
        )
        pose = torch.cat(ctx.held_asset_offset.subtract(pos, quat), dim=1)
        held.write_root_pose_to_sim_index(root_pose=pose, env_ids=all_ids)
        held.write_root_com_velocity_to_sim_index(root_velocity=torch.zeros(n, 6, device=dev), env_ids=all_ids)

    # bolt axis (world) and the direction towards the assembled pose
    a_pos, a_quat = ctx.profile.assembled_offset.apply(fixed)
    axis = math_utils.quat_apply(a_quat, torch.tensor([[0.0, 0.0, 1.0]], device=dev).expand(n, -1))
    down = -axis  # the nut starts above the assembled pose along the axis

    results = []
    for sign in (+1.0, -1.0):
        env.reset()
        place_nut(args.start_fraction)
        forces = (args.force * down).unsqueeze(1)
        torques = (sign * args.torque * axis).unsqueeze(1)
        held.permanent_wrench_composer.set_forces_and_torques_index(forces=forces, torques=torques, is_global=True)
        alive = torch.ones(n, dtype=torch.bool, device=dev)
        success = torch.zeros(n, dtype=torch.bool, device=dev)
        z_hist, last_z = [], torch.zeros(n, device=dev)
        last_xy, last_tilt = torch.zeros(n, device=dev), torch.zeros(n, device=dev)
        why: dict[str, int] = {}
        for _ in range(args.steps):
            _, _, term, trunc, _ = env.step(zero)
            z = ctx.z_distance.clone()
            success |= alive & ctx.is_success
            last_z = torch.where(alive, z, last_z)  # freeze an env's value once its episode ended
            last_xy = torch.where(alive, ctx.xy_distance, last_xy)
            last_tilt = torch.where(alive, ctx.euler_xy_diff, last_tilt)
            for name in e.termination_manager.active_terms:
                why[name] = why.get(name, 0) + int((e.termination_manager.get_term(name) & alive).sum())
            alive &= ~(term | trunc)
            z_hist.append(float(last_z.median()) * 1e3)
        held.permanent_wrench_composer.set_forces_and_torques_index(
            forces=torch.zeros_like(forces), torques=torch.zeros_like(torques), is_global=True
        )
        results.append(
            {
                "torque_sign": sign,
                "success_frac": float(success.float().mean()),
                "episode_ended_frac": float((~alive).float().mean()),
                "z_start_mm": z_hist[0],
                "z_end_mm_median": z_hist[-1],
                "xy_end_mm_median": float(last_xy.median()) * 1e3,
                "tilt_end_rad_median": float(last_tilt.median()),
                "terminations": why,
                "nan": bool(torch.isnan(last_z).any()),
                "z_trace_mm": z_hist[:: max(1, args.steps // 10)],
            }
        )
        print("THREADCHECK", json.dumps(results[-1]))
    Path(args.result_file).write_text(json.dumps({"backend": args.backend, "runs": results}))


def run_worker(argv: list[str], log: Path):
    cmd = [sys.executable, __file__, "--viz", "none", *argv]
    env = {**os.environ, "OMNI_KIT_ACCEPT_EULA": "YES"}
    with open(log, "w") as f:
        proc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, env=env, timeout=1800)
    if proc.returncode != 0:
        raise RuntimeError(f"worker failed ({proc.returncode}), see {log}")


def main():
    parser = parse_args()
    if "--worker" in sys.argv:
        from isaaclab.app import add_launcher_args, launch_simulation

        add_launcher_args(parser)
        args = parser.parse_args()
        simulation = contextlib.ExitStack()
        simulation.enter_context(launch_simulation(None, args))
        try:
            worker(args)
        except BaseException:
            import traceback

            Path(args.result_file).with_suffix(".error").write_text(traceback.format_exc())
            raise
        finally:
            simulation.close()
        return

    args = parser.parse_args()
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = Path(args.out_dir) if args.out_dir else Path(__file__).parent / "logs" / "nist_nut_thread_check" / stamp
    out.mkdir(parents=True, exist_ok=True)
    results, failed = [], []
    for backend in args.backends:
        print(f"[INFO] {backend}")
        res = out / f"{backend}.json"
        argv = ["--worker", "--backend", backend, "--assembly", args.assembly, "--num_envs", str(args.num_envs),
                "--steps", str(args.steps), "--start_fraction", str(args.start_fraction), "--force", str(args.force),
                "--torque", str(args.torque), "--stack_log2", str(args.stack_log2), "--result_file", str(res)]
        try:
            run_worker(argv, out / f"{backend}.log")
            results.append(json.loads(res.read_text()))
        except (RuntimeError, subprocess.TimeoutExpired) as exc:
            print(f"[WARN] {backend} failed: {exc}")
            failed.append(backend)
    (out / "results.json").write_text(json.dumps(results, indent=1))
    lines = [
        f"# NIST nut threading check ({args.assembly})",
        "",
        f"{args.num_envs} envs, {args.steps} env steps per torque sign, start at assembly fraction {args.start_fraction} "
        f"(1 = bolt tip), force {args.force} N along the bolt axis, torque ±{args.torque} N m about it, zero robot actions. "
        "`z` = nut height above the assembled pose (median over envs); success = the env's own assembled criterion.",
        "",
        "| backend | torque sign | success | episode ended | z start (mm) | z end (mm) | xy off (mm) | tilt (rad) | terminations |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in results:
        for run in r["runs"]:
            lines.append(
                f"| {r['backend']} | {run['torque_sign']:+.0f} | {run['success_frac']:.0%} | {run['episode_ended_frac']:.0%} | "
                f"{run['z_start_mm']:.1f} | {run['z_end_mm_median']:.1f} | "
                f"{run['xy_end_mm_median']:.2f} | {run['tilt_end_rad_median']:.3f} | "
                + ", ".join(f"{k} {v}" for k, v in run["terminations"].items() if v)
                + " |"
            )
    for b in failed:
        lines.append(f"| {b} | failed (see the log) | | | | |")
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    print((out / "summary.md").read_text())


if __name__ == "__main__":
    main()
