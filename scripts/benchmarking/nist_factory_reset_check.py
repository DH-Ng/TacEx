"""Reset robustness of the NIST Factory env (``IsaacContrib-Factory-Franka``) on PhysX vs. Newton.

Isaac Lab notes that a reset state with overlapping parts is pushed apart by PhysX, while Newton (MuJoCo) can diverge to
NaN. This script steps the env with random actions and counts what the reset curriculum does to each backend:

- ``resets``: number of terminated or truncated envs (each one is followed by a reset of the env).
- NaN check, every step: observations, rewards and the root pose / joint positions of every articulation and rigid object.
  ``first_nan_step`` is the first env step with a NaN (``null`` = none).
- ``flung``: env-steps in which some object is more than ``--fling_distance`` metres away from its env origin, i.e.
  diverged without producing a NaN.
- Throughput including resets (env steps per second), a rough number: random actions, no policy.

The assembly is selected with a preset (``--assembly``, default the nut-threading ``nut_thread_m16``).

Every backend runs in a fresh Isaac Sim process (``--worker``).

Usage (from the TacEx directory):
    uv run --extra isaacsim python scripts/benchmarking/nist_factory_reset_check.py
    uv run --extra isaacsim python scripts/benchmarking/nist_factory_reset_check.py --num_envs 256 --steps 1000

Results: ``scripts/benchmarking/logs/nist_factory_reset_check/<timestamp>/`` (results.json, summary.md).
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
BACKENDS = ("physx", "newton_mjwarp")  # names of the physics presets of the task


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--backends", nargs="+", default=list(BACKENDS), choices=BACKENDS)
    p.add_argument("--assembly", type=str, default="nut_thread_m16", help="Assembly preset of the task.")
    p.add_argument("--num_envs", type=int, default=128)
    p.add_argument("--steps", type=int, default=600, help="Env steps with random actions.")
    p.add_argument("--fling_distance", type=float, default=5.0, help="Distance (m) from the env origin that counts as flung.")
    p.add_argument("--stack_log2", type=int, default=None, help="PhysX only: gpu_collision_stack_size = 2**N bytes (the Factory preset asks for 2**32-1).")
    p.add_argument("--out_dir", type=str, default=None)
    p.add_argument("--worker", action="store_true", help="Internal: run one Isaac Sim process.")
    p.add_argument("--backend", choices=BACKENDS, default="physx", help="Internal.")
    p.add_argument("--result_file", type=str, default=None, help="Internal.")
    return p


def worker(args):
    import time

    import torch

    import gymnasium as gym

    import isaaclab_tasks  # noqa: F401  registers the tasks
    import isaaclab_tasks.contrib.nist.config  # noqa: F401
    from isaaclab_tasks.utils.hydra import resolve_task_config

    env_cfg, _ = resolve_task_config(
        TASK, "rsl_rl_cfg_entry_point", overrides=[f"presets={args.assembly}", f"physics={args.backend}"]
    )
    env_cfg.scene.num_envs = args.num_envs
    if args.stack_log2 is not None and args.backend == "physx":
        phys = env_cfg.sim.physics
        phys = getattr(phys, "isaacsim_physx", None) or phys  # PhysxAutoCfg wraps the concrete cfg
        phys.gpu_collision_stack_size = 2**args.stack_log2
        print("[INFO] gpu_collision_stack_size =", phys.gpu_collision_stack_size, type(phys).__name__)
    env = gym.make(TASK, cfg=env_cfg)
    e = env.unwrapped
    device = e.device
    obs, _ = env.reset()
    action_dim = e.action_manager.total_action_dim

    def entity_states():
        """(name, root position relative to the env origin, joint positions or None) of every entity."""
        for name, art in e.scene.articulations.items():
            yield name, art.data.root_pos_w.torch - e.scene.env_origins, art.data.joint_pos.torch
        for name, obj in e.scene.rigid_objects.items():
            yield name, obj.data.root_pos_w.torch - e.scene.env_origins, None

    def has_nan(*tensors):
        return any(t is not None and not bool(torch.isfinite(t).all()) for t in tensors)

    resets = nan_steps = flung_env_steps = 0
    first_nan_step = None
    nan_fields: set[str] = set()
    torch.cuda.synchronize()
    start = time.perf_counter()
    for step in range(args.steps):
        actions = torch.randn(args.num_envs, action_dim, device=device).clamp(-1.0, 1.0)
        obs, rew, terminated, truncated, _ = env.step(actions)
        resets += int((terminated | truncated).sum())
        bad = []
        policy_obs = obs["policy"] if isinstance(obs, dict) else obs
        if has_nan(policy_obs if torch.is_tensor(policy_obs) else None, rew):
            bad.append("obs_or_reward")
        for name, pos, joints in entity_states():
            if has_nan(pos, joints):
                bad.append(name)
            else:
                flung_env_steps += int((pos.norm(dim=-1) > args.fling_distance).sum())
        if bad:
            nan_steps += 1
            nan_fields.update(bad)
            if first_nan_step is None:
                first_nan_step = step
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    result = {
        "backend": args.backend,
        "assembly": args.assembly,
        "num_envs": args.num_envs,
        "steps": args.steps,
        "resets": resets,
        "nan_steps": nan_steps,
        "first_nan_step": first_nan_step,
        "nan_fields": sorted(nan_fields),
        "flung_env_steps": flung_env_steps,
        "env_steps_per_s_with_resets": args.num_envs * args.steps / elapsed,
    }
    Path(args.result_file).write_text(json.dumps(result))
    print("RESETCHECK", json.dumps(result))


def run_worker(argv: list[str], log: Path):
    cmd = [sys.executable, __file__, "--viz", "none", *argv]
    env = {**os.environ, "OMNI_KIT_ACCEPT_EULA": "YES"}
    with open(log, "w") as f:
        proc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, env=env, timeout=1800)
    if proc.returncode != 0:
        raise RuntimeError(f"worker failed ({proc.returncode}), see {log}")


def write_report(out: Path, results: list[dict], failed: list[str], args):
    (out / "results.json").write_text(json.dumps(results, indent=1))
    lines = [
        f"# NIST Factory reset check ({args.assembly})",
        "",
        f"{args.num_envs} envs, {args.steps} env steps with random actions. `flung` = env-steps with an object more than "
        f"{args.fling_distance:g} m from its env origin. Throughput includes resets and is rough.",
        "",
        "| backend | resets | steps with NaN | first NaN step | NaN in | flung env-steps | env steps/s |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in results:
        first = "-" if r["first_nan_step"] is None else r["first_nan_step"]
        fields = ", ".join(r["nan_fields"]) or "-"
        lines.append(
            f"| {r['backend']} | {r['resets']} | {r['nan_steps']} | {first} | {fields} | {r['flung_env_steps']} | "
            f"{r['env_steps_per_s_with_resets']:,.0f} |"
        )
    for b in failed:
        lines.append(f"| {b} | failed (see the log) | | | | | |")
    (out / "summary.md").write_text("\n".join(lines) + "\n")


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

            traceback.print_exc()
            Path(args.result_file).with_suffix(".error").write_text(traceback.format_exc())
            raise
        finally:
            simulation.close()
        return

    args = parser.parse_args()
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = Path(args.out_dir) if args.out_dir else Path(__file__).parent / "logs" / "nist_factory_reset_check" / stamp
    out.mkdir(parents=True, exist_ok=True)
    results, failed = [], []
    for backend in args.backends:
        print(f"[INFO] {backend}")
        res_file = out / f"{backend}.json"
        try:
            run_worker(
                ["--worker", "--backend", backend, "--assembly", args.assembly, "--num_envs", str(args.num_envs),
                 "--steps", str(args.steps), *(["--stack_log2", str(args.stack_log2)] if args.stack_log2 else []), "--fling_distance", str(args.fling_distance), "--result_file", str(res_file)],
                out / f"{backend}.log",
            )
            results.append(json.loads(res_file.read_text()))
        except (RuntimeError, subprocess.TimeoutExpired) as exc:
            print(f"[WARN] {backend} failed: {exc}")
            failed.append(backend)
    write_report(out, results, failed, args)
    print(f"[INFO] results in {out}")
    print((out / "summary.md").read_text())


if __name__ == "__main__":
    main()
