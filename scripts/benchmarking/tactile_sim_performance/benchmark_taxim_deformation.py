"""Benchmark: Taxim's gel deformation models, "gaussian" (pyramid of blurs) vs. "sheet" (stretched sheet).

Scene as in ``benchmark_tacsl_tacex_taxim.py``: ``num_envs`` envs, each with ``--num_sensors`` GelSight Mini sensors
(TacEx ``GelSightSensor`` + Taxim) and one test shape per sensor, pressing sinusoidally 0..1.5 mm. Configurations:
``gaussian`` and ``sheet`` with every ``--iterations`` value.

Every (configuration, num_envs) runs in a fresh Isaac Sim process (``--worker``). Measured per run:

- ``taxim_ms``: the optical simulation alone (Taxim on the current height maps of all sensors),
- ``update_ms``: sensor update (camera depth readout + Taxim), ``step_ms``: physics + rendering,
- tactile images per second, peak VRAM above idle (NVML, device-wide) and PyTorch peak allocation,
- sheet only: error of the deformation with this number of iterations against ``--reference_iterations`` (height maps
  of the deepest press), as height (um) and in the rendered image (8 bit levels).

Timings are only meaningful if no other process uses the GPU; the driver lists other GPU processes and records them.

Usage (Isaac Lab python):
    python scripts/benchmarking/tactile_sim_performance/benchmark_taxim_deformation.py
    python scripts/benchmarking/tactile_sim_performance/benchmark_taxim_deformation.py --num_envs 1 16 64 \\
        --iterations 25 100 --with_shadow --sheet_length_mm 1.0

Results: ``scripts/benchmarking/tactile_sim_performance/logs/taxim_deformation/<timestamp>/``
(results.csv, results.json, summary.md, benchmark.png, samples/*.png).
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import datetime
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from benchmark_tacsl_tacex_taxim import DEFAULT_SHAPES, _gel_top_z, _resolution_arg, _system_info, parse_resolution

PRESS_MAX_M = 0.0015
RETRACT_M = 0.002
PRESS_PERIOD_STEPS = 60
SENSOR_SPACING_M = 0.06
ENV_SPACING_M = 0.5
TACTILE_CAMERA_NAME = "TactileCamera"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", nargs="+", default=["gaussian", "sheet"], choices=["gaussian", "sheet"])
    parser.add_argument("--iterations", nargs="+", type=int, default=[25, 50], help="sheet solver iterations")
    parser.add_argument("--num_envs", nargs="+", type=int, default=[1, 4, 16, 64])
    parser.add_argument("--num_sensors", type=int, default=1, help="sensors per env")
    parser.add_argument("--resolution", type=_resolution_arg, default="320x240", help="camera and tactile image, WxH")
    parser.add_argument("--with_shadow", action="store_true", help="simulate Taxim shadows")
    parser.add_argument("--sheet_length_mm", type=float, default=0.6)
    parser.add_argument("--sheet_bending_mm", type=float, default=0.0)
    parser.add_argument("--reference_iterations", type=int, default=2000, help="for the sheet's accuracy")
    parser.add_argument("--steps", type=int, default=180, help="measured steps per run")
    parser.add_argument("--warmup", type=int, default=30, help="unmeasured steps before measuring")
    parser.add_argument("--timeout", type=int, default=900, help="seconds per run before it is killed")
    parser.add_argument("--out_dir", type=str, default=None)
    # worker mode (internal)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--model", type=str, help=argparse.SUPPRESS)
    parser.add_argument("--iters", type=int, default=0, help=argparse.SUPPRESS)
    parser.add_argument("--envs", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--result", type=str, help=argparse.SUPPRESS)
    parser.add_argument("--baseline_vram_mib", type=float, default=0.0, help=argparse.SUPPRESS)
    return parser.parse_args()


def config_name(model: str, iterations: int) -> str:
    return model if model == "gaussian" else f"sheet {iterations} it"


"""
Worker: one (configuration, num_envs) run in its own Isaac Sim process.
"""

_SIMULATION = contextlib.ExitStack()
"""Holds the launched app of a worker process (closing on function return would end it early)."""


def run_worker(args):
    from isaaclab.app import launch_simulation

    _SIMULATION.enter_context(launch_simulation(None, {"headless": True, "enable_cameras": True}))

    import numpy as np
    import torch

    import cv2
    import pynvml

    import isaaclab.sim as sim_utils
    from isaaclab.assets import RigidObject, RigidObjectCfg

    from tacex import GelSightSensor

    from tacex_assets import TACEX_ASSETS_DATA_DIR
    from tacex_assets.sensors.gelsight_mini import GELSIGHT_MINI_TAXIM_CFG

    width, height = parse_resolution(args.resolution)
    result = {
        "config": config_name(args.model, args.iters),
        "model": args.model,
        "iterations": args.iters if args.model == "sheet" else None,
        "num_envs": args.envs,
        "num_sensors": args.num_sensors,
        "resolution": args.resolution,
        "with_shadow": args.with_shadow,
        "status": "ok",
    }
    pynvml.nvmlInit()
    gpu = pynvml.nvmlDeviceGetHandleByIndex(0)

    def gpu_used_mib() -> float:
        return pynvml.nvmlDeviceGetMemoryInfo(gpu).used / 2**20

    try:
        t_init = time.perf_counter()
        gel_top_z = _gel_top_z([GELSIGHT_MINI_TAXIM_CFG])
        dt = 1.0 / 60.0
        sim_utils.create_new_stage()
        sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=dt, device="cuda"))

        num_envs, num_sensors = args.envs, args.num_sensors
        cols = int(np.ceil(np.sqrt(num_envs)))
        env_origins = torch.zeros(num_envs, 3)
        for e in range(num_envs):
            env_origins[e, 0], env_origins[e, 1] = (e % cols) * ENV_SPACING_M, (e // cols) * ENV_SPACING_M
            sim_utils.create_prim(f"/World/envs/env_{e}", "Xform", translation=tuple(env_origins[e].tolist()))

        sensor_asset = sim_utils.UsdFileCfg(
            usd_path=f"{TACEX_ASSETS_DATA_DIR}/Sensors/GelSight_Mini/Sensor.usd",
            rigid_props=sim_utils.RigidBodyPropertiesCfg(rigid_body_enabled=False),
            collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=False),
        )
        for k in range(num_sensors):
            sensor_asset.func(
                f"/World/envs/env_.*/Sensor_{k}", sensor_asset, translation=(k * SENSOR_SPACING_M, 0.0, 0.0)
            )

        # one test shape per sensor, tip down onto the gel; dynamic without gravity, posed every step
        shapes = []
        for k in range(num_sensors):
            cfg = RigidObjectCfg(
                prim_path=f"/World/envs/env_.*/Shape_{k}",
                spawn=sim_utils.UsdFileCfg(
                    usd_path=(
                        f"{TACEX_ASSETS_DATA_DIR}/Props/tactile_test_shapes/{DEFAULT_SHAPES[k % len(DEFAULT_SHAPES)]}"
                    ),
                    rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=False, disable_gravity=True),
                ),
                init_state=RigidObjectCfg.InitialStateCfg(
                    pos=(k * SENSOR_SPACING_M, 0.0, gel_top_z + RETRACT_M), rot=(0.0, 1.0, 0.0, 0.0)
                ),
            )
            shapes.append(RigidObject(cfg))

        base = GELSIGHT_MINI_TAXIM_CFG.replace(
            sensor_camera_cfg=GELSIGHT_MINI_TAXIM_CFG.sensor_camera_cfg.replace(
                resolution=(width, height), prim_name=TACTILE_CAMERA_NAME
            )
        )
        parameters = {"deform_model": args.model}
        if args.model == "sheet":
            parameters |= {
                "sheet_iterations": args.iters,
                "sheet_length_mm": args.sheet_length_mm,
                "sheet_bending_mm": args.sheet_bending_mm,
            }
        base = base.replace(
            optical_sim_cfg=base.optical_sim_cfg.replace(
                tactile_img_res=(width, height),
                with_shadow=args.with_shadow,
                taxim_parameters={"simulator": parameters},
            )
        )
        sensors = [
            GelSightSensor(
                base.replace(
                    prim_path=f"/World/envs/env_.*/Sensor_{k}",
                    data_types=["height_map", "tactile_rgb"],
                    debug_vis=False,
                )
            )
            for k in range(num_sensors)
        ]
        sim.reset()

        zero_velocity = torch.zeros(num_envs, 6, device="cuda")

        def set_press(press_m: float):
            for k, shape in enumerate(shapes):
                position = env_origins.clone()
                position[:, 0] += k * SENSOR_SPACING_M
                position[:, 2] = gel_top_z - press_m
                quat = torch.tensor([0.0, 1.0, 0.0, 0.0]).repeat(num_envs, 1)
                shape.write_root_pose_to_sim(torch.cat([position, quat], dim=-1).to("cuda"))
                shape.write_root_velocity_to_sim(zero_velocity)

        def press_at(step: int) -> float:
            return PRESS_MAX_M * 0.5 * (1 - np.cos(2 * np.pi * step / PRESS_PERIOD_STEPS))

        # warmup over whole presses, so caches are filled before measuring
        for i in range(args.warmup):
            set_press(press_at(i))
            sim.step()
            for sensor in sensors:
                sensor.update(dt, force_recompute=True)
        torch.cuda.synchronize()
        result["init_s"] = time.perf_counter() - t_init

        step_ms, update_ms, taxim_ms, contact_fraction = [], [], [], []
        vram_peak, deepest = gpu_used_mib(), None
        torch.cuda.reset_peak_memory_stats()
        sample_step = min(PRESS_PERIOD_STEPS // 2, args.steps - 1)
        for i in range(args.steps):
            t0 = time.perf_counter()
            set_press(press_at(i))
            sim.step()
            torch.cuda.synchronize()
            t1 = time.perf_counter()
            for sensor in sensors:
                sensor.update(dt, force_recompute=True)
            torch.cuda.synchronize()
            t2 = time.perf_counter()
            # Taxim alone, on the height maps of this step
            for sensor in sensors:
                sensor.optical_simulator.optical_simulation()
            torch.cuda.synchronize()
            t3 = time.perf_counter()
            step_ms.append((t1 - t0) * 1000)
            update_ms.append((t2 - t1) * 1000)
            taxim_ms.append((t3 - t2) * 1000)
            if i % 10 == 0:
                vram_peak = max(vram_peak, gpu_used_mib())
            if i == sample_step:
                deepest = [sensor.data.output["height_map"].clone() for sensor in sensors]
                contact_fraction = [float((h < 0).float().mean()) for h in deepest]
                images = [
                    (sensor.data.output["tactile_rgb"][0].clamp(0, 1) * 255).byte().cpu().numpy() for sensor in sensors
                ]
                out = Path(args.result).parent.parent / "samples" / f"{Path(args.result).stem}.png"
                out.parent.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(out), np.concatenate(images, axis=1)[..., ::-1])
        torch_peak = torch.cuda.max_memory_allocated() / 2**20

        if not max(contact_fraction) > 0:
            raise RuntimeError("No shape touches a gel at the deepest press, the benchmark would be meaningless.")

        images_per_step = num_envs * num_sensors
        for name, values in (("step", step_ms), ("update", update_ms), ("taxim", taxim_ms)):
            result[f"{name}_ms_median"] = float(np.median(values))
            result[f"{name}_ms_p95"] = float(np.percentile(values, 95))
        result.update(
            images_per_s=float(
                images_per_step / ((result["step_ms_median"] + result["update_ms_median"]) / 1000),
            ),
            taxim_images_per_s=float(images_per_step / (result["taxim_ms_median"] / 1000)),
            vram_peak_mib=float(vram_peak),
            vram_above_idle_mib=float(vram_peak - args.baseline_vram_mib),
            torch_peak_mib=float(torch_peak),
        )

        if args.model == "sheet":
            # one sensor, a few envs at a time: the reference is only a matter of time, not of memory
            simulator = sensors[0].optical_simulator
            taxim = simulator._taxim
            height_maps = deepest[0][:16].to(taxim.device)
            outputs = {}
            for iterations in (args.iters, args.reference_iterations):
                taxim.sim_params.sheet_iterations = iterations
                with torch.no_grad():
                    # Taxim has no public accessor for the deformed gel
                    gel = taxim._TaximTorch__compute_gel_pad_deformation(height_maps)[0]
                    image = taxim.render_direct(height_maps, with_shadow=args.with_shadow, orig_hm_fmt=False)
                outputs[iterations] = gel, image
            gel, image = outputs[args.iters]
            reference_gel, reference_image = outputs[args.reference_iterations]
            result.update(
                gel_error_max_um=float((gel - reference_gel).abs().max() * 1000),
                image_error_max_levels=float((image - reference_image).abs().max() * 255),
            )
    except Exception as e:  # report the failure instead of crashing without a result
        import traceback

        oom = "out of memory" in str(e).lower()
        result.update(status="oom" if oom else "error", error=f"{type(e).__name__}: {e}", trace=traceback.format_exc())

    Path(args.result).write_text(json.dumps(result, indent=2))
    # exit right away: the result is written, and Kit's close() can hang (the process exit frees the GPU)
    sys.stdout.flush()
    os._exit(0)


"""
Driver: runs every configuration and collects the results.
"""


def other_gpu_processes(pynvml, gpu) -> list[dict]:
    processes = []
    for process in pynvml.nvmlDeviceGetComputeRunningProcesses(gpu):
        if process.pid == os.getpid():
            continue
        try:
            command = Path(f"/proc/{process.pid}/cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace")
        except OSError:
            command = "?"
        memory = (process.usedGpuMemory or 0) / 2**20
        processes.append({"pid": process.pid, "memory_mib": memory, "command": command[:120]})
    return processes


COLUMNS = [
    "config", "model", "iterations", "num_envs", "num_sensors", "resolution", "with_shadow", "status",
    "taxim_ms_median", "taxim_ms_p95", "update_ms_median", "update_ms_p95", "step_ms_median", "step_ms_p95",
    "taxim_images_per_s", "images_per_s", "vram_above_idle_mib", "vram_peak_mib", "torch_peak_mib",
    "gel_error_max_um", "image_error_max_levels", "gpu_busy_before_pct", "init_s", "error",
]  # fmt: skip


def write_summary(path: Path, system: dict, args, results: list[dict], others: list[dict]):
    lines = ["# Taxim deformation benchmark", ""]
    lines += [
        f"- {key}: {value:.1f}" if isinstance(value, float) else f"- {key}: {value}" for key, value in system.items()
    ]
    lines += [
        (
            f"- resolution {args.resolution}, shadows {args.with_shadow}, {args.num_sensors} sensor(s) per env,"
            f" {args.steps} steps, sheet length {args.sheet_length_mm} mm, bending {args.sheet_bending_mm} mm"
        ),
        "- other GPU processes at start: "
        + (", ".join(f"pid {p['pid']} ({p['memory_mib']:.0f} MiB)" for p in others) or "none"),
        "",
        "Medians per step. `x gaussian` compares the Taxim time with gaussian at the same number of envs.",
        "",
        (
            "| config | envs | Taxim ms | x gaussian | Taxim img/s | update ms | sim step ms | img/s | VRAM GiB |"
            " torch GiB | gel err um | image err |"
        ),
        "|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|",
    ]
    gaussian = {
        r["num_envs"]: r["taxim_ms_median"] for r in results if r["status"] == "ok" and r["model"] == "gaussian"
    }
    for r in results:
        if r["status"] != "ok":
            lines.append(f"| {r['config']} | {r['num_envs']} | {r['status']} |" + " |" * 9)
            continue
        ratio = f"{r['taxim_ms_median'] / gaussian[r['num_envs']]:.1f}" if r["num_envs"] in gaussian else ""
        error = f"{r['gel_error_max_um']:.1f} | {r['image_error_max_levels']:.1f}" if "gel_error_max_um" in r else " | "
        lines.append(
            f"| {r['config']} | {r['num_envs']} | {r['taxim_ms_median']:.1f} | {ratio} |"
            f" {r['taxim_images_per_s']:.0f} | {r['update_ms_median']:.1f} | {r['step_ms_median']:.1f} |"
            f" {r['images_per_s']:.0f} | {r['vram_above_idle_mib'] / 1024:.2f} | {r['torch_peak_mib'] / 1024:.2f} |"
            f" {error} |"
        )
    path.write_text("\n".join(lines) + "\n")


def plot(path: Path, args, results: list[dict]):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    panels = [
        ("taxim_ms_median", "Taxim time per step (ms)", 1.0),
        ("taxim_images_per_s", "Taxim images per second", 1.0),
        ("images_per_s", "images per second incl. sim step", 1.0),
        ("vram_above_idle_mib", "VRAM above idle (GiB)", 1 / 1024),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    configs = list(dict.fromkeys(r["config"] for r in results))
    for ax, (key, title, scale) in zip(axes.flat, panels):
        for config in configs:
            rows = [r for r in results if r["config"] == config and r["status"] == "ok"]
            ax.plot([r["num_envs"] for r in rows], [r[key] * scale for r in rows], marker="o", label=config)
        ax.set_xscale("log", base=2)
        ax.set_xticks(args.num_envs, [str(n) for n in args.num_envs])
        ax.set_xlabel("envs")
        ax.set_title(title, loc="left")
        ax.set_ylim(bottom=0)
        ax.grid(alpha=0.3)
    axes.flat[0].legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def run_driver(args):
    import pynvml

    out_dir = Path(args.out_dir) if args.out_dir else None
    if out_dir is None:
        stamp = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        out_dir = Path(__file__).resolve().parent / "logs" / "taxim_deformation" / stamp
    (out_dir / "runs").mkdir(parents=True, exist_ok=True)

    pynvml.nvmlInit()
    gpu = pynvml.nvmlDeviceGetHandleByIndex(0)
    system = _system_info(pynvml, gpu)
    others = other_gpu_processes(pynvml, gpu)
    for process in others:
        print(
            f"WARNING: another process uses the GPU (pid {process['pid']}, {process['memory_mib']:.0f} MiB):"
            f" {process['command']}"
        )

    configs = [
        (model, iterations) for model in args.models for iterations in ([0] if model == "gaussian" else args.iterations)
    ]
    print(f"{len(configs) * len(args.num_envs)} runs ({len(configs)} configs x {len(args.num_envs)} num_envs)")
    results = []
    for num_envs in args.num_envs:
        for model, iterations in configs:
            name = config_name(model, iterations)
            run_name = f"{name.replace(' ', '_')}_envs{num_envs}"
            result_file = out_dir / "runs" / f"{run_name}.json"
            result_file.unlink(missing_ok=True)
            log_file = out_dir / "runs" / f"{run_name}.log"
            memory = pynvml.nvmlDeviceGetMemoryInfo(gpu).used / 2**20
            busy = pynvml.nvmlDeviceGetUtilizationRates(gpu).gpu
            cmd = [
                sys.executable, os.path.abspath(__file__), "--worker", "--model", model, "--iters", str(iterations),
                "--envs", str(num_envs), "--num_sensors", str(args.num_sensors), "--resolution", args.resolution,
                "--sheet_length_mm", str(args.sheet_length_mm), "--sheet_bending_mm", str(args.sheet_bending_mm),
                "--reference_iterations", str(args.reference_iterations), "--steps", str(args.steps),
                "--warmup", str(args.warmup), "--result", str(result_file), "--baseline_vram_mib", str(memory),
            ]  # fmt: skip
            if args.with_shadow:
                cmd.append("--with_shadow")
            print(f"[{name:>14} | envs {num_envs:>3}] running ...", end=" ", flush=True)
            with open(log_file, "w") as log:
                with contextlib.suppress(subprocess.TimeoutExpired):
                    subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, timeout=args.timeout)
            if result_file.exists():
                result = json.loads(result_file.read_text())
            else:
                result = {
                    "config": name,
                    "model": model,
                    "num_envs": num_envs,
                    "status": "timeout/crash",
                    "error": f"no result, see {log_file.name}",
                }
            result["gpu_busy_before_pct"] = busy
            results.append(result)
            if result["status"] == "ok":
                accuracy = ""
                if "gel_error_max_um" in result:
                    accuracy = f", gel error {result['gel_error_max_um']:.1f} um"
                print(
                    f"Taxim {result['taxim_ms_median']:7.1f} ms, update {result['update_ms_median']:7.1f} ms,"
                    f" {result['images_per_s']:6.0f} img/s{accuracy}",
                    flush=True,
                )
            else:
                print(f"{result['status']}: {result.get('error', '')[:150]}", flush=True)

            # keep the results of an interrupted benchmark
            (out_dir / "results.json").write_text(
                json.dumps(
                    {"system": system, "other_gpu_processes": others, "args": vars(args), "results": results}, indent=2
                )
            )
            with open(out_dir / "results.csv", "w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=COLUMNS, extrasaction="ignore")
                writer.writeheader()
                writer.writerows(results)
            write_summary(out_dir / "summary.md", system, args, results, others)

    plot(out_dir / "benchmark.png", args, results)
    print(f"\nDONE, results: {out_dir}")


if __name__ == "__main__":
    cli_args = parse_args()
    if cli_args.worker:
        run_worker(cli_args)
    else:
        run_driver(cli_args)
