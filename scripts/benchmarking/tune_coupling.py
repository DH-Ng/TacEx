"""Searches the filter setting of the UIPC -> PhysX coupling (``UipcIsaacCouplingCfg.smoothing``) automatically.

Runs the gripping task of ``benchmark_uipc_attachment.py`` for several values. A value passes if all its runs lift the
cube, end in a static force balance of the gripper (finger drive vs. gel force) and at rest. Passing values are ranked by
the slip of the object, then by the noise of the gel force. Each refinement round adds values between the best one and
its neighbours. The result holds for this scene (Franka gripper, 10 ms steps).

Usage (Isaac Lab python):
    python scripts/benchmarking/tune_coupling.py
    python scripts/benchmarking/tune_coupling.py --gel_youngs_modulus 0.3 --repeats 3
    python scripts/benchmarking/tune_coupling.py --attachment soft_position --values 0.2 0.4

Every run takes one to a few minutes. Results: ``logs/uipc_coupling_tuning/<timestamp>/`` next to this script
(tuning.json and the benchmark results of every value).
"""

from __future__ import annotations

import argparse
import datetime
import json
import math
import statistics
import subprocess
import sys
from pathlib import Path

BENCHMARK = Path(__file__).resolve().parent / "benchmark_uipc_attachment.py"
CONFIG = "UipcIsaacCouplingCfg(smoothing={:.3g})"
DEFAULT_VALUES = [0.15, 0.3, 0.6]
LIMITS = (0.02, 1.0)


def check(run: dict, args) -> list[str]:
    """Why a benchmark run does not pass (empty: it passes)."""
    if run["status"] != "ok":
        return [run["status"]]
    problems = []
    if not run["lifted"]:
        problems.append("not lifted")
    limit = max(args.max_balance_error, 0.1 * run["force_hold_mean_N"])
    if run["balance_err_N"] > limit:
        problems.append(f"force balance error {run['balance_err_N']:.2f} N > {limit:.2f} N")
    if run["finger_speed_rest_mm_s"] > args.max_rest_speed:
        problems.append(f"finger speed at rest {run['finger_speed_rest_mm_s']:.2f} mm/s")
    return problems


def summarize(value: float, runs: list[dict], args) -> dict:
    problems = sorted({p for run in runs for p in check(run, args)}) or ([] if runs else ["no results"])
    entry = {"value": value, "passed": not problems, "problems": problems, "runs": len(runs)}
    ok = [run for run in runs if run["status"] == "ok"]
    for key in ("slip_mm", "force_hold_std_N", "force_hold_mean_N", "balance_err_N"):
        entry[key] = statistics.median(run[key] for run in ok) if ok else None
    return entry


def rank(entry: dict) -> tuple:
    """Sort key, best first: passing, then least slip (resolution 0.1 mm), then least force noise."""
    if not entry["passed"]:
        return (1, entry["runs"] == 0, entry["balance_err_N"] if entry["balance_err_N"] is not None else math.inf, 0)
    return (0, False, round(entry["slip_mm"], 1), entry["force_hold_std_N"])


def refine(entries: list[dict], limits: tuple[float, float]) -> list[float]:
    """Values between the best one and its neighbours (geometric mean), beyond the outermost one if it is the best."""
    values = sorted(entry["value"] for entry in entries)
    best = min(entries, key=rank)["value"]
    i = values.index(best)
    below = values[i - 1] if i > 0 else best / 4.0
    above = values[i + 1] if i + 1 < len(values) else best * 4.0
    new = [math.sqrt(best * below), math.sqrt(best * above)]
    new = [min(max(v, limits[0]), limits[1]) for v in new]
    return sorted({v for v in new if all(not math.isclose(v, old, rel_tol=0.05) for old in values)})


def run_setting(value: float, args, out_dir: Path) -> list[dict]:
    result_dir = out_dir / f"smoothing_{value:.4g}"
    cmd = [
        sys.executable, str(BENCHMARK), "--attachments", args.attachment, "--couplings", "explicit",
        "--objects", args.object, "--repeats", str(args.repeats), "--timeout", str(args.timeout),
        "--gel_youngs_modulus", str(args.gel_youngs_modulus), "--smoothing", str(value), "--out_dir", str(result_dir),
    ]  # fmt: skip
    subprocess.run(cmd, stdout=subprocess.DEVNULL, check=False)
    results = result_dir / "results.json"
    return json.loads(results.read_text())["results"] if results.exists() else []


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--values", nargs="+", type=float, default=DEFAULT_VALUES, help="Values of smoothing.")
    parser.add_argument("--refine", type=int, default=1, help="Refinement rounds around the best value.")
    parser.add_argument("--repeats", type=int, default=2, help="Runs per setting, all have to pass.")
    parser.add_argument("--attachment", default="carrier", choices=["carrier", "carrier_vertex", "soft_position"])
    parser.add_argument("--object", default="rigid", choices=["rigid", "soft"])
    parser.add_argument("--gel_youngs_modulus", type=float, default=0.15, help="[MPa]")
    parser.add_argument("--max_balance_error", type=float, default=0.5, help="[N], or 10 %% of the force if larger.")
    parser.add_argument("--max_rest_speed", type=float, default=1.0, help="Finger speed at rest [mm/s].")
    parser.add_argument("--timeout", type=int, default=600, help="Seconds per run.")
    parser.add_argument("--out_dir", type=str, default=None)
    args = parser.parse_args()

    stamp = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    out_dir = Path(args.out_dir) if args.out_dir else BENCHMARK.parent / "logs" / "uipc_coupling_tuning" / stamp
    out_dir.mkdir(parents=True, exist_ok=True)

    entries = []
    values = args.values
    for round_index in range(args.refine + 1):
        for value in values:
            print(f"[round {round_index}] {CONFIG.format(value)} ...", end=" ", flush=True)
            entry = summarize(value, run_setting(value, args, out_dir), args)
            entries.append(entry)
            if entry["passed"]:
                print(
                    f"passed: slip {entry['slip_mm']:.2f} mm, force std {entry['force_hold_std_N']:.2f} N", flush=True
                )
            else:
                print("failed: " + "; ".join(entry["problems"]), flush=True)
            (out_dir / "tuning.json").write_text(json.dumps({"args": vars(args), "settings": entries}, indent=2))
        values = refine(entries, LIMITS)
        if not values:
            break

    best = min(entries, key=rank)
    print(f"\nResults: {out_dir}")
    if not best["passed"]:
        sys.exit("No value passed. Try other --values or a smaller time step.")
    print(f"Best setting: {CONFIG.format(best['value'])}")


if __name__ == "__main__":
    main()
