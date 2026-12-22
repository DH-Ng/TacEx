"""Evaluate a trained assembly policy, then check the result with a scripted turning motion.

Every episode has two parts. The policy runs as long as a training episode, and its success is measured at the end.
Then the motions of :mod:`tacex_tasks.assembly.utils.screw_motion` take over:

* nut: first pull upwards without turning (skip with ``--no-pull``). The screwing can thread a nut which the policy only
  put on the bolt, so ``threaded`` only counts nuts which held this pull (``held_after_policy``). Nuts which only thread
  with the script are ``threaded_by_script``.
* nut: screw it in, regrasping when the wrist runs out, and pull upwards. A threaded nut goes down with the thread
  pitch and does not come off.
* gear: turn the held gear back and forth. If the teeth mesh, the small and the large gear turn with it.

"threaded" uses the true pose of the nut. "threaded (robot)" only uses the TCP, as on the real robot, so comparing the
two tells how far to trust the real check. Other tasks are only evaluated, without motion.

Usage (from the TacEx directory)::

    uv run --no-sync python scripts/demos/assembly/screw_after_policy.py \
        --checkpoint wandb:<entity>/tacex_nut_threading/<run>/model_150.pt --num_envs 32 --episodes 128 --save

For a check of the check, ``--policy_steps 0`` skips the policy: the nut is not on the bolt then, so no episode may
count as threaded.

``--control`` checks the pull, with a script which uses the true poses in place of the policy: ``resting`` puts the nut
on the bolt tip without turning (the pull should lift it), ``engaged`` also screws it in first (it should hold)::

    uv run --no-sync python scripts/demos/assembly/screw_after_policy.py --control resting --num_envs 32
"""

import argparse
import contextlib
import csv
import json
import math
import subprocess
import sys
import traceback
from datetime import datetime
from pathlib import Path

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--task", default="TacEx-Assembly-NutThread-Franka-v0")
parser.add_argument("--checkpoint", help="rsl_rl checkpoint, a file or wandb:<entity>/<project>/<run>.")
parser.add_argument("--num_envs", type=int, default=1, help="Parallel envs.")
parser.add_argument("--episodes", type=int, help="Episodes to evaluate, default: one per env.")
parser.add_argument("--seed", type=int, default=0)
parser.add_argument(
    "--save", nargs="?", const="logs/eval", help="Write summary.json and episodes.csv to a new folder in this one."
)
parser.add_argument(
    "--stochastic", action="store_true", help="Sample the actions with the exploration noise, as during training."
)
parser.add_argument("--no_script", action="store_true", help="Only evaluate the policy.")
parser.add_argument("--no-pull", dest="pull", action="store_false", help="Nut: do not pull before screwing.")
parser.add_argument("--control", choices=("resting", "engaged"), help="Nut: place it by script instead of the policy.")
parser.add_argument("--control_turns", type=float, default=0.75, help="Turns of --control engaged.")
parser.add_argument("--policy_steps", type=int, help="Steps of the policy, default: one training episode.")
parser.add_argument("--start_yaw", type=float, nargs=2, help="Gripper yaw at reset [rad], as the run was trained.")
parser.add_argument("--turns", type=float, default=1.0, help="Nut: turns of the screwing.")
parser.add_argument("--gear_angle", type=float, default=60.0, help="Gear: sweep to both sides [deg].")
parser.add_argument("--video", help="Folder for a video of the run (needs --viz newton_gl).")
add_launcher_args(parser)
args = parser.parse_args()
if not (args.checkpoint or args.control):
    parser.error("--checkpoint is required without --control")
if args.control and "Nut" not in args.task:
    parser.error("--control is only for the nut")

simulation = contextlib.ExitStack()
simulation.enter_context(launch_simulation(None, args))

import gymnasium as gym
import torch
from rsl_rl.runners import OnPolicyRunner

from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, handle_deprecated_rsl_rl_cfg
from isaaclab_rl.utils.wandb import is_wandb_checkpoint, resolve_wandb_checkpoint

import isaaclab.utils.math as math_utils

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils.hydra import resolve_task_config

import tacex_tasks  # noqa: F401
from tacex_tasks.assembly.utils.screw_motion import (
    M16_PITCH,
    PHASE_NAMES,
    PULL,
    TURN,
    PullMotion,
    ScrewMotion,
    SweepMotion,
    holds_after_pull,
    is_threaded,
    stays_held,
    wrap,
    yaw_of,
)

_OPEN = 0.02
"""Finger position of the open gripper [m], clear of the corners of the M16 nut."""
_GEARS = ("held_asset", "small_gear", "large_gear")


class Sim:
    """What the script reads from the envs and commands to them."""

    def __init__(self, env):
        self.env = env
        self.base = env.unwrapped
        self.robot = self.base.scene["robot"]
        self.term = self.base.action_manager.get_term("arm_action")
        self.context = self.base.termination_manager.get_term_cfg("progress_context").func
        self.fingers = self.robot.find_joints("panda_finger_.*")[0]
        self.wrist = self.robot.find_joints("panda_joint7")[0][0]
        self.unidirectional_yaw = self.term.cfg.unidirectional_yaw

    def tcp(self):
        return self.term.tracker.ee_pose_b

    def wrist_pos(self):
        return self.robot.data.joint_pos.torch[:, self.wrist]

    def wrist_limits(self) -> tuple[float, float]:
        return tuple(self.robot.data.joint_pos_limits.torch[0, self.wrist].tolist())

    def gripper_width(self):
        return self.robot.data.joint_pos.torch[:, self.fingers].sum(dim=1)

    def part_yaw(self, name: str = "held_asset"):
        return yaw_of(self.base.scene[name].data.root_quat_w.torch)

    def part_height(self):
        held, _ = self.context.held_asset_offset.apply(self.context.held_asset)
        return held[:, 2].clone()

    def step(self, action, gripper_open) -> None:
        padded = torch.zeros(len(action), self.term.action_dim, device=action.device)
        padded[:, :6] = action
        target = _OPEN * gripper_open.float().unsqueeze(1).expand(-1, len(self.fingers))
        self.robot.set_joint_position_target_index(target=target, joint_ids=self.fingers)
        self.env.step(padded)


def motion_args(sim: Sim) -> dict:
    return {
        "step_dt": sim.base.step_dt,
        "position_scale": sim.term.cfg.position_scale,
        "rotation_scale": sim.term.cfg.rotation_scale,
    }


class PhaseLog:
    """Print what a motion does: every change with one env, else how many envs are in which phase."""

    def __init__(self, name: str):
        self.name, self.step, self.last = name, 0, None
        print(f"[INFO] {name}: start", flush=True)

    def __call__(self, motion) -> None:
        counts = {p: int((motion.phase == p).sum()) for p in PHASE_NAMES}
        if args.num_envs == 1:
            text = next(PHASE_NAMES[p] for p, n in counts.items() if n)
        else:
            text = ", ".join(f"{PHASE_NAMES[p]} {n}" for p, n in counts.items() if n)
        # many envs change all the time, so only every 2 s of simulation
        due = args.num_envs == 1 or self.step % 50 == 0 or bool(motion.done.all())
        if due and text != self.last:
            print(f"[INFO] {self.name}, step {self.step}: {text}", flush=True)
            self.last = text
        self.step += 1


def pull_test(sim: Sim) -> dict[str, torch.Tensor]:
    """Pull before anything turns the nut, so the result is the one of the policy."""
    motion = PullMotion(*sim.tcp(), **motion_args(sim))
    log = PhaseLog("pull test")
    start_height, start_width = sim.part_height(), sim.gripper_width()
    pulled_height, width_change = start_height.clone(), torch.zeros_like(start_height)
    while True:
        action, gripper_open = motion.step(*sim.tcp())
        log(motion)
        # the last step of the pull
        pulling = motion.phase == PULL
        pulled_height = torch.where(pulling, sim.part_height(), pulled_height)
        width_change = torch.where(pulling, sim.gripper_width() - start_width, width_change)
        if motion.done.all():
            break
        sim.step(action, gripper_open)
    rise = pulled_height - start_height
    # still on the bolt: a nut which slipped out of the fingers did not rise either
    on_bolt = sim.context.position_centered & (sim.context.z_distance < sim.base.cfg.task.depth)
    held = (rise < 0.002) & on_bolt
    held_robot = stays_held(motion.rise, width_change)
    print(f"[INFO] pull test: {int(held.sum())}/{args.num_envs} nuts held", flush=True)
    return {
        "pull_rise_mm": rise * 1e3,
        "held_after_policy": held,
        "held_after_policy_robot": held_robot,
    }


def place_nut(sim: Sim) -> None:
    """Put the nut on the bolt with the true poses, and screw it in for ``--control engaged``."""
    fixed = sim.base.scene["fixed_asset"]
    tip = torch.tensor(sim.base.cfg.task.tip.pos, device=sim.base.device).expand(args.num_envs, 3)
    motion = PullMotion(*sim.tcp(), **motion_args(sim))  # only for its pose actions
    closed = torch.zeros(args.num_envs, dtype=torch.bool, device=sim.base.device)
    # 8 mm above the tip, then over the bolt, then down until it rests
    for name, steps in (("lifting", 75), ("centring", 100), ("lowering", 250)):
        print(f"[INFO] control: {name}", flush=True)
        for _ in range(steps):
            pos, quat = sim.tcp()
            held, _ = sim.context.held_asset_offset.apply(sim.context.held_asset)
            tip_w = fixed.data.root_pos_w.torch + math_utils.quat_apply(fixed.data.root_quat_w.torch, tip)
            error = math_utils.quat_apply_inverse(sim.robot.data.root_quat_w.torch, tip_w - held)
            target = pos.clone()
            if name == "lowering":
                target[:, :2] += error[:, :2]
                target[:, 2] -= 0.002
            else:
                target[:, 2] += error[:, 2] + 0.008
                if name == "centring":
                    target[:, :2] += error[:, :2]
            sim.step(motion._action(pos, quat, target, torch.zeros_like(pos[:, 0])), closed)
    if args.control == "engaged":
        screwing = ScrewMotion(*sim.tcp(), sim.wrist_limits(), turns=args.control_turns, **motion_args(sim))
        log = PhaseLog("control: screwing in")
        for _ in range(round(args.control_turns * 2000) + 1000):
            action, gripper_open = screwing.step(*sim.tcp(), sim.wrist_pos())
            log(screwing)
            if screwing.done.all():
                break
            sim.step(action, gripper_open)


def screw(sim: Sim) -> dict[str, torch.Tensor]:
    motion = ScrewMotion(*sim.tcp(), sim.wrist_limits(), turns=args.turns, **motion_args(sim))
    log = PhaseLog("screwing")
    start_height, previous = sim.part_height(), sim.part_yaw()
    start_width = sim.gripper_width()
    turned = torch.zeros_like(start_height)
    released = torch.zeros_like(start_height)
    pull_height, pulled = start_height.clone(), torch.zeros_like(motion.done)
    # the longest way: all turns with the slowest wrist, then a few regrasps
    for _ in range(round(args.turns * 2000) + 1000):
        action, gripper_open = motion.step(*sim.tcp(), sim.wrist_pos())
        log(motion)
        current, height = sim.part_yaw(), sim.part_height()
        entering = (motion.phase == PULL) & ~pulled
        pull_height = torch.where(entering, height, pull_height)
        pulled |= entering
        delta = torch.where(pulled, 0.0, wrap(current - previous))
        turned -= delta
        released -= torch.where(motion.phase == TURN, 0.0, delta)
        previous = current
        if motion.done.all():
            break
        sim.step(action, gripper_open)
    down, rise = start_height - pull_height, sim.part_height() - pull_height
    finished = motion.done
    width_change = sim.gripper_width() - start_width
    return {
        "script_finished": finished,
        "regrasps": motion.regrasps,
        "turned_deg": torch.rad2deg(turned),
        "down_mm": down * 1e3,
        "expected_down_mm": turned / (2.0 * math.pi) * M16_PITCH * 1e3,
        "rise_mm": rise * 1e3,
        "dropped": start_height - sim.part_height() > 0.01,
        "released_turn_deg": torch.rad2deg(released),
        "robot_turned_deg": torch.rad2deg(motion.turned),
        "robot_rise_mm": motion.rise * 1e3,
        "robot_width_change_mm": width_change * 1e3,
        "threaded": finished & is_threaded(turned, down, rise),
        "threaded_robot": finished & holds_after_pull(motion.turned, motion.rise, width_change),
    }


def turn_gear(sim: Sim) -> dict[str, torch.Tensor]:
    motion = SweepMotion(*sim.tcp(), angle=math.radians(args.gear_angle), **motion_args(sim))
    previous = {name: sim.part_yaw(name) for name in _GEARS}
    total = {name: torch.zeros_like(previous[name]) for name in _GEARS}
    log = PhaseLog("turning the gear")
    for _ in range(3000):
        action, gripper_open = motion.step(*sim.tcp())
        log(motion)
        for name in _GEARS:
            current = sim.part_yaw(name)
            total[name] += wrap(current - previous[name]).abs()
            previous[name] = current
        if motion.done.all():
            break
        sim.step(action, gripper_open)
    results = {f"{name}_turned_deg": torch.rad2deg(total[name]) for name in _GEARS}
    held = total["held_asset"]
    results["script_finished"] = motion.done
    results["meshed"] = (held > math.radians(args.gear_angle)) & (total["small_gear"] > 0.3 * held)
    results["meshed"] &= total["large_gear"] > 0.3 * held
    return results


def wilson(successes: float, n: int) -> tuple[float, float]:
    """95 % confidence interval of a rate."""
    z, p = 1.96, successes / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, centre - half), min(1.0, centre + half)


def summarize(rows: list[dict]) -> dict:
    summary = {}
    for key in rows[0]:
        # the numbers of the screwing mean nothing for a nut which fell
        screwing = ("turned_deg", "down_mm", "expected_down_mm", "rise_mm", "released_turn_deg")
        values = [row[key] for row in rows if not (key in screwing and row.get("dropped"))]
        if not values:
            continue
        if isinstance(values[0], bool):
            low, high = wilson(sum(values), len(values))
            summary[key] = {"rate": sum(values) / len(values), "count": sum(values), "ci95": [low, high]}
        else:
            t = torch.tensor(values, dtype=torch.float64)
            summary[key] = {"mean": t.mean().item(), "std": t.std().item() if len(t) > 1 else 0.0,
                            "median": t.median().item()}  # fmt: skip
    return summary


def main() -> None:
    episodes = args.episodes or args.num_envs
    env_cfg, agent_cfg = resolve_task_config(args.task, "rsl_rl_cfg_entry_point", overrides=["physics=newton_mjwarp"])
    env_cfg.seed = args.seed
    env_cfg.scene.num_envs = args.num_envs
    env_cfg.events.live_plot_windows = None
    reset = env_cfg.events.reset_strategies.params
    # states to sample the episodes from, building them takes about 1 s per 20
    reset["state_table_size"] = min(4096, max(512, 2 * episodes))
    ik = reset["reset_term"].params["terms"]["reset_end_effector"].params
    if args.start_yaw:
        ik["pose_range_b"]["yaw"] = tuple(args.start_yaw)
    start_yaw = ik["pose_range_b"]["yaw"]
    success_height = env_cfg.task.inserted_height
    policy_steps = args.policy_steps
    if policy_steps is None:
        policy_steps = round(env_cfg.task.episode_length_s / (env_cfg.sim.dt * env_cfg.decimation))
    # one episode for the policy and the script
    env_cfg.episode_length_s = 1.0e4
    for name in ("oob", "abnormal", "wrist_limit"):
        setattr(env_cfg.terminations, name, None)
    motion = None
    if not args.no_script:
        motion = screw if "Nut" in args.task else turn_gear if "Gear" in args.task else None

    env = gym.make(args.task, cfg=env_cfg, render_mode="rgb_array" if args.video else None)
    if args.video:
        length = math.ceil(episodes / args.num_envs) * (policy_steps + 2000)
        env = gym.wrappers.RecordVideo(
            env, args.video, step_trigger=lambda step: step == 0, video_length=length, disable_logger=True
        )
    env = RslRlVecEnvWrapper(env)
    agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, __import__("importlib.metadata").metadata.version("rsl-rl-lib"))
    checkpoint = args.checkpoint
    if is_wandb_checkpoint(checkpoint):
        checkpoint = resolve_wandb_checkpoint(checkpoint)
    if not args.control:
        runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
        runner.load(checkpoint)
        policy = runner.get_inference_policy(device=env.unwrapped.device)
    sim = Sim(env)

    rows = []
    with torch.inference_mode():
        while len(rows) < episodes:
            sim.term.cfg.unidirectional_yaw = sim.unidirectional_yaw
            env.reset()
            if args.control:
                sim.term.cfg.unidirectional_yaw = False
                place_nut(sim)
            else:
                policy.reset(torch.ones(args.num_envs, dtype=torch.bool, device=sim.base.device))
                obs = env.get_observations()
                for step in range(policy_steps):
                    if step % 250 == 0:
                        print(f"[INFO] policy, step {step}/{policy_steps}", flush=True)
                    action = runner.alg.actor(obs, stochastic_output=True) if args.stochastic else policy(obs)
                    obs = env.step(action)[0]
            height, offset = sim.context.z_distance.clone(), sim.context.xy_distance.clone()
            results = {
                "success": sim.context.position_centered & (height < success_height),
                "height_mm": height * 1e3,
                "offset_mm": offset * 1e3,
            }
            if motion is not None:
                # the script turns both ways
                sim.term.cfg.unidirectional_yaw = False
                if motion is screw and args.pull:
                    results |= pull_test(sim)
                results |= motion(sim)
                if "held_after_policy" in results:
                    held, held_robot = results["held_after_policy"], results["held_after_policy_robot"]
                    results["threaded_by_script"] = results["threaded"] & ~held
                    results["threaded"] &= held
                    results["threaded_robot"] &= held_robot
            columns = {key: value.tolist() for key, value in results.items()}
            rows += [dict(zip(columns, values)) for values in zip(*columns.values())]
            done = min(len(rows), episodes)
            print(f"[INFO] {done}/{episodes} episodes, success {sum(r['success'] for r in rows[:done]) / done:.1%}")
    rows = rows[:episodes]
    env.close()

    summary = summarize(rows)
    print(f"[RESULT] {args.task}, {episodes} episodes, seed {args.seed}")
    for key, value in summary.items():
        if "rate" in value:
            low, high = value["ci95"]
            print(
                f"[RESULT] {key:24} {value['rate']:7.1%}  ({value['count']}/{episodes}, 95 % CI {low:.1%}-{high:.1%})"
            )
        else:
            print(f"[RESULT] {key:24} {value['mean']:8.2f} +- {value['std']:.2f} (median {value['median']:.2f})")

    if args.save:
        out = Path(args.save) / f"{datetime.now():%Y%m%d_%H%M%S}_{args.task}"
        out.mkdir(parents=True)
        git = subprocess.run(["git", "describe", "--always", "--dirty"], capture_output=True, text=True)
        config = vars(args) | {
            "episodes": episodes,
            "policy_steps": policy_steps,
            "start_yaw": list(start_yaw),
            "success_height_m": success_height,
            "checkpoint_file": str(checkpoint),
            "commit": git.stdout.strip(),
        }
        (out / "summary.json").write_text(json.dumps({"config": config, "results": summary}, indent=1, default=str))
        with open(out / "episodes.csv", "w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(f"[INFO] saved to {out}")


try:
    main()
except BaseException:
    # closing the simulation can end the process before Python reports the error
    traceback.print_exc()
    sys.stderr.flush()
    raise
finally:
    simulation.close()
