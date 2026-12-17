"""Speed benchmark: reach task throughput on PhysX vs. Newton, by number of environments.

Runs the reach task (Franka + GelSight Mini gripper, rigid gelpads) with random actions and measures env steps per second
for each backend and number of envs. Random actions drive the gripper into the ground and into itself now and then, so
there is some contact, but the load is light and uneven: the numbers are a guide, not a contact-heavy benchmark.

Backends (``--backends``) are the ones of ``physics_backend_press_test.py`` (same settings, the contact budget of
``newton_factory`` and ``newton_elliptic`` grows with the number of envs):

- ``physx``: task default.
- ``newton``: Newton MJWarp, Isaac Lab reach preset (pyramidal cone, ``impratio`` 1, 2 substeps).
- ``newton_factory``: Isaac Lab Factory settings (solver ``newton``, 16 substeps).
- ``newton_elliptic``: ``newton_factory`` with an elliptic friction cone and ``impratio`` 10 (the setting that matches the
  PhysX friction, see ``docs/source/framework_details/physics_backends.md``).

Every (backend, num_envs) runs in a fresh Isaac Sim process (``--worker``). The GPU memory is the device-wide
``nvidia-smi`` reading after the run minus the one before the env was created; other processes on the GPU change it, so
treat it as rough (it can even come out negative).

Usage (from the TacEx directory):
    uv run --extra isaacsim python scripts/benchmarking/physics_backend_speed_benchmark.py
    uv run --extra isaacsim python scripts/benchmarking/physics_backend_speed_benchmark.py --backends physx newton_elliptic \\
        --num_envs 64 512 --steps 200

Do not run other GPU jobs at the same time: they change the timings.

Results: ``scripts/benchmarking/logs/physics_backend_speed_benchmark/<timestamp>/`` (results.json, summary.md).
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

sys.path.insert(0, str(Path(__file__).parent))
from physics_backend_press_test import BACKENDS, TASK, physics_cfg  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--backends", nargs="+", default=list(BACKENDS), choices=BACKENDS)
    p.add_argument("--num_envs", nargs="+", type=int, default=[64, 512, 2048])
    p.add_argument("--warmup", type=int, default=20, help="Env steps before the timing starts.")
    p.add_argument("--steps", type=int, default=100, help="Timed env steps.")
    p.add_argument("--out_dir", type=str, default=None)
    p.add_argument("--worker", action="store_true", help="Internal: run one Isaac Sim process.")
    p.add_argument("--backend", choices=BACKENDS, default="physx", help="Internal.")
    p.add_argument("--n", type=int, default=64, help="Internal.")
    p.add_argument("--result_file", type=str, default=None, help="Internal.")
    return p


def gpu_memory_mib() -> int | None:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], text=True
        )
        return int(out.split()[0])
    except (OSError, subprocess.CalledProcessError, ValueError):
        return None


def worker(args):
    import time

    import torch

    import gymnasium as gym

    from isaaclab_tasks.utils.parse_cfg import parse_env_cfg

    import tacex_tasks  # noqa: F401

    mem_before = gpu_memory_mib()
    cfg = parse_env_cfg(TASK, device="cuda:0", num_envs=args.n)
    cfg.episode_length_s = 1000.0  # no resets while timing
    physics = physics_cfg(args.backend, num_envs=args.n)
    if physics is not None:
        cfg.sim.physics = physics
    env = gym.make(TASK, cfg=cfg)
    env.reset()

    def actions():
        return torch.randn(args.n, 6, device="cuda:0") * 0.5

    for _ in range(args.warmup):
        env.step(actions())
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(args.steps):
        env.step(actions())
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    mem_after = gpu_memory_mib()
    result = {
        "backend": args.backend,
        "num_envs": args.n,
        "env_steps_per_s": args.n * args.steps / elapsed,
        "ms_per_env_step": 1e3 * elapsed / args.steps,
        "gpu_mem_gb": None if mem_before is None or mem_after is None else (mem_after - mem_before) / 1024,
    }
    Path(args.result_file).write_text(json.dumps(result))
    print("BENCH", json.dumps(result))


def run_worker(argv: list[str], log: Path):
    cmd = [sys.executable, __file__, "--viz", "none", *argv]
    env = {**os.environ, "OMNI_KIT_ACCEPT_EULA": "YES"}
    with open(log, "w") as f:
        proc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, env=env, timeout=1200)
    if proc.returncode != 0:
        raise RuntimeError(f"worker failed ({proc.returncode}), see {log}")


def write_report(out: Path, results: list[dict], args):
    (out / "results.json").write_text(json.dumps(results, indent=1))
    by = {(r["backend"], r["num_envs"]): r for r in results}
    lines = [
        "# Reach task speed: PhysX vs. Newton",
        "",
        f"Env steps per second (step time in ms in brackets), random actions, {args.warmup} warm-up and {args.steps} timed "
        "steps. Failed runs are marked `failed`.",
        "",
        "| envs | " + " | ".join(args.backends) + " |",
        "|---|" + "---|" * len(args.backends),
    ]
    for n in args.num_envs:
        cells = []
        for b in args.backends:
            r = by.get((b, n))
            cells.append("failed" if r is None else f"{r['env_steps_per_s']:,.0f} ({r['ms_per_env_step']:.1f})")
        lines.append(f"| {n} | " + " | ".join(cells) + " |")
    lines += ["", "GPU memory (GB, device-wide reading, rough):", "", "| envs | " + " | ".join(args.backends) + " |",
              "|---|" + "---|" * len(args.backends)]
    for n in args.num_envs:
        cells = []
        for b in args.backends:
            r = by.get((b, n))
            mem = None if r is None else r["gpu_mem_gb"]
            cells.append("-" if mem is None else f"{mem:.2f}")
        lines.append(f"| {n} | " + " | ".join(cells) + " |")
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
        finally:
            simulation.close()
        return

    args = parser.parse_args()
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = (
        Path(args.out_dir)
        if args.out_dir
        else Path(__file__).parent / "logs" / "physics_backend_speed_benchmark" / stamp
    )
    out.mkdir(parents=True, exist_ok=True)
    results = []
    for n in args.num_envs:
        for backend in args.backends:
            print(f"[INFO] {backend}, {n} envs")
            res_file = out / f"{backend}_{n}.json"
            try:
                run_worker(
                    ["--worker", "--backend", backend, "--n", str(n), "--warmup", str(args.warmup), "--steps",
                     str(args.steps), "--result_file", str(res_file)],
                    out / f"{backend}_{n}.log",
                )
                results.append(json.loads(res_file.read_text()))
            except (RuntimeError, subprocess.TimeoutExpired) as exc:  # e.g. out of memory: keep going
                print(f"[WARN] {backend}, {n} envs failed: {exc}")
    write_report(out, results, args)
    print(f"[INFO] results in {out}")
    print((out / "summary.md").read_text())


if __name__ == "__main__":
    main()
