"""Measures force vs. indentation depth of a GelSight gelpad with a Franka robot (franky). No force gauge needed.

Setup: the sensor is mounted on the robot with the gel facing down, a flat indenter (e.g. a flat cylinder) is fixed to
the table. Move the robot so that the gel is 1-3 mm above the indenter and parallel to it, then start this script. It
presses straight down in small steps, back up again, and fits ``force = stiffness * (travel - contact_travel)``.

The force is the robot's external force estimate. It is coarse (about 1 N), so it is zeroed before every press, loading
and unloading are both recorded and the press is repeated. With ``--scale``, the indenter stands on a kitchen scale
and you type in its reading (grams) at every step instead, which is more accurate.

The robot moves downwards: keep the user stop at hand. Safety limits: ``--max_depth`` after first contact,
``--max_force`` and ``--max_travel`` from the start pose.

    python scripts/sensor_calibration/press_test_franka.py --robot_ip <ip> --output press.csv

Use the printed stiffness with ``fit_gel_stiffness_sim.py``.
"""

import argparse
import csv
import numpy as np
import time

GRAVITY = 9.81


def fit_stiffness(travel_mm: np.ndarray, force: np.ndarray) -> tuple[float, float, float]:
    """Least squares fit of ``F = k * max(0, travel - z0)``. Returns k (N/mm), z0 (mm) and the RMS error (N)."""
    best = None
    for z0 in np.arange(travel_mm.min() - 0.5, travel_mm.max(), 0.01):
        depth = np.clip(travel_mm - z0, 0.0, None)
        if not depth.any():
            continue
        k = float(depth @ force / (depth @ depth))
        error = float(np.sqrt(np.mean((k * depth - force) ** 2)))
        if best is None or error < best[2]:
            best = (k, float(z0), error)
    return best


def press(args, move_to, measure_travel, read_force) -> list[tuple[float, float, str]]:
    """One press down and up. Returns (travel in mm, force in N, direction) per step.

    Args:
        move_to: Moves the sensor to ``travel`` mm below the start pose.
        measure_travel: Measured travel in mm (differs from the commanded one, the arm gives way under load).
        read_force: Force on the gel in N.
    """
    samples, contact, step = [], None, 0
    while True:
        travel, force = measure_travel(), read_force()
        samples.append((travel, force, "load"))
        print(f"  down  travel {travel:6.2f} mm  force {force:6.2f} N")
        if contact is None and force > args.contact_force:
            contact = travel
        if force >= args.max_force:
            print("  force limit reached")
            break
        if contact is not None and travel - contact >= args.max_depth - 1e-6:
            break
        if (step + 1) * args.step > args.max_travel + 1e-6:
            print("  travel limit reached" + ("" if contact is not None else " without contact"))
            break
        step += 1
        move_to(step * args.step)
    for i in range(step - 1, -1, -1):
        move_to(i * args.step)
        travel, force = measure_travel(), read_force()
        samples.append((travel, force, "unload"))
        print(f"  up    travel {travel:6.2f} mm  force {force:6.2f} N")
    return samples


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--robot_ip", required=True)
    parser.add_argument("--output", default="press.csv")
    parser.add_argument("--step", type=float, default=0.1, help="Step size in mm.")
    parser.add_argument("--max_depth", type=float, default=2.0, help="Depth after first contact in mm (gel limit 2.5).")
    parser.add_argument("--max_force", type=float, default=10.0, help="In N.")
    parser.add_argument("--max_travel", type=float, default=5.0, help="Travel from the start pose in mm.")
    parser.add_argument("--contact_force", type=float, default=0.4, help="Force which counts as contact, in N.")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--settle", type=float, default=1.0, help="Wait after every step in s (gel creeps).")
    parser.add_argument("--scale", action="store_true", help="Type in the reading of a kitchen scale (grams).")
    args = parser.parse_args()
    if not (0 < args.step <= 0.25 and 0 < args.max_depth <= 2.5 and 0 < args.max_travel <= 10):
        parser.error("Allowed: step <= 0.25 mm, max_depth <= 2.5 mm, max_travel <= 10 mm.")

    from franky import Affine, CartesianMotion, Robot

    robot = Robot(args.robot_ip)
    robot.recover_from_errors()
    robot.relative_dynamics_factor = 0.01
    # backstop of the robot itself (reflex stop), above the limit of this script
    robot.set_collision_behavior(20.0, 2.0 * args.max_force)

    start = robot.current_cartesian_state.pose.end_effector_pose
    position, quat = np.array(start.translation), np.array(start.quaternion)
    print(f"Start position {position.round(4)} m. The robot presses down by up to {args.max_travel} mm.")
    if input("Gel just above the indenter and parallel to it? [y/N] ").strip().lower() != "y":
        return

    def move_to(travel_mm: float):
        robot.move(CartesianMotion(Affine(position - [0.0, 0.0, travel_mm / 1000], quat)))

    def measure_travel() -> float:
        z = robot.current_cartesian_state.pose.end_effector_pose.translation[2]
        return float(position[2] - z) * 1000

    def raw_force_z() -> float:
        time.sleep(args.settle)
        values = []
        for _ in range(100):
            values.append(robot.state.O_F_ext_hat_K[2])
            time.sleep(0.005)
        return float(np.mean(values))

    rows = []
    try:
        for repeat in range(args.repeats):
            print(f"Press {repeat + 1}/{args.repeats}")
            move_to(0.0)
            if args.scale:
                input("Tare the scale, then press Enter.")

                def read_force() -> float:
                    time.sleep(args.settle)
                    return abs(float(input("    scale reading [g]: "))) / 1000 * GRAVITY

            else:
                tare = raw_force_z()

                def read_force(tare=tare) -> float:
                    return abs(raw_force_z() - tare)

            rows += [(repeat, *sample) for sample in press(args, move_to, measure_travel, read_force)]
    finally:
        robot.recover_from_errors()
        move_to(0.0)  # upwards only
        if rows:
            with open(args.output, "w", newline="") as file:
                writer = csv.writer(file)
                writer.writerow(["repeat", "travel_mm", "force_N", "direction"])
                writer.writerows(rows)
            print(f"Saved {len(rows)} samples to {args.output}")

    k, z0, error = fit_stiffness(np.array([r[1] for r in rows]), np.array([r[2] for r in rows]))
    print(f"Stiffness {k:.2f} N/mm, contact at {z0:.2f} mm travel, RMS error {error:.2f} N")


if __name__ == "__main__":
    main()
