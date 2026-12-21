# Copyright (c) 2022-2026, The TacEx Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
"""Grasp experiment: how soft can the Newton gelpads be before the part slips out of the gripper?

For every value of a sweep the envs are reset, the gripper closes and then moves with random actions for 60 steps.
Reported per value: indentation of the right gelpad (PhysX gets 2.5 mm) and how far the part moved relative to the
gripper during the random motion (a large maximum means that the part was dropped in some env).

Modes:
  solref       raw MuJoCo contact time constant of the gelpad shapes (what ``mdp.set_gelpad_compliance`` sets).
               Values: time constants [s]. Larger is softer.
  force_space  Newton's force-space contact stiffness ``shape_material_ke`` [N/m] with damping ratio ``--zeta``, which
               MuJoCo-Warp scales by the effective mass of the two bodies. Only used if both shapes are in that mode,
               so by default all shapes get the value; ``--pads_only`` changes only the gelpads. Values: stiffness.

Examples:
    OMNI_KIT_ACCEPT_EULA=YES uv run --no-sync python scripts/experiments/newton_gelpad_compliance.py --viz none \\
        --task TacEx-Assembly-NutThread-Franka-Tactile-v0 --mode solref --values 0.015 0.02 0.03
    OMNI_KIT_ACCEPT_EULA=YES uv run --no-sync python scripts/experiments/newton_gelpad_compliance.py --viz none \\
        --mode force_space --values 1e3 3e3 1e4 --zeta 1.0

Takes about 2 min per task with the default 16 envs. Needs Isaac Sim, since the sensors are rendered.
"""

import argparse
import sys

import torch

from isaaclab.app import add_launcher_args, launch_simulation

from isaaclab_tasks.utils import resolve_task_config, setup_preset_cli

import tacex_tasks  # noqa: F401  (registers the tasks)

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--task", default="TacEx-Assembly-PegInsert-Franka-Tactile-v0")
parser.add_argument("--mode", choices=["solref", "force_space"], default="solref")
parser.add_argument("--values", type=float, nargs="+", default=None, help="Sweep values (default depends on the mode).")
parser.add_argument("--friction", type=float, default=1.5, help="Friction of the gelpads (solref mode).")
parser.add_argument("--zeta", type=float, default=1.0, help="Damping ratio, kd = zeta * 2 * sqrt(ke) (force_space).")
parser.add_argument("--pads_only", action="store_true", help="force_space: only the gelpad shapes.")
parser.add_argument("--num_envs", type=int, default=16)
parser.add_argument("--warmup_steps", type=int, default=15, help="Steps with zero action, the gripper closes.")
parser.add_argument("--move_steps", type=int, default=60, help="Steps with random actions.")
add_launcher_args(parser)
args, hydra_args = setup_preset_cli(parser)
if not any(a.startswith("physics=") for a in hydra_args):
    hydra_args.append("physics=newton_mjwarp")
sys.argv = [sys.argv[0], *hydra_args]
if args.values is None:
    args.values = [0.015, 0.02, 0.03] if args.mode == "solref" else [1e3, 3e3, 1e4, 3e4, 1e5]

cfg, _ = resolve_task_config(args.task, "rsl_rl_cfg_entry_point")
cfg.scene.num_envs = args.num_envs
cfg.events.reset_strategies.params["state_table_size"] = 64  # a small reset bank, the default takes minutes
cfg.log_dir = "/tmp/newton_gelpad_compliance"

with launch_simulation(cfg, args):
    import gymnasium as gym
    import numpy as np
    import warp as wp
    from isaaclab_newton.physics import NewtonManager

    from tacex_tasks.assembly.mdp import set_gelpad_compliance
    from tacex_tasks.assembly.mdp.tactile import part_keypoints

    env = gym.make(args.task, cfg=cfg).unwrapped
    env.reset()
    zero = torch.zeros(env.num_envs, env.action_manager.total_action_dim, device=env.device)
    sensor = env.scene["gsmini_right"]

    model = NewtonManager.get_model()
    pads = np.array([i for i, label in enumerate(model.shape_label) if "gelpad" in label])
    n_shapes = len(model.shape_label)
    base = {
        "ke": model.shape_material_ke.numpy().copy(),
        "kd": model.shape_material_kd.numpy().copy(),
        "mode": model.mujoco.solref_mode.numpy().copy(),
    }

    def write(array, values) -> None:
        array.assign(wp.array(values, dtype=array.dtype, device=array.device))

    def configure(value: float) -> None:
        if args.mode == "solref":
            env.cfg.task.gelpad_timeconst = value
            env.cfg.task.gelpad_friction = args.friction
            env._gelpad_model_id = None  # apply again
            set_gelpad_compliance(env, None)
            return
        ids = pads if args.pads_only else np.arange(n_shapes)
        ke, kd, mode = base["ke"].copy(), base["kd"].copy(), base["mode"].copy()
        ke[ids] = value
        kd[ids] = args.zeta * 2.0 * np.sqrt(value)
        mode[ids] = 0  # SOLREF_MODE_FORCE_SPACE
        write(model.shape_material_ke, ke)
        write(model.shape_material_kd, kd)
        write(model.mujoco.solref_mode, mode)

    def measure(label: str) -> None:
        with torch.inference_mode():
            env.reset()
            for _ in range(args.warmup_steps):
                env.step(zero)
            start = part_keypoints(env).clone()
            for _ in range(args.move_steps):
                env.step(2 * torch.rand_like(zero) - 1)
        moved = (part_keypoints(env) - start).norm(dim=-1).amax(-1)[env.episode_length_buf > args.move_steps]
        depth = sensor.indentation_depth
        print(
            f"RESULT {args.task.split('-')[2]} {label}: indentation mm median {depth.median():.2f} "
            f"min {depth.min():.2f} max {depth.max():.2f}, part moved mm median {moved.median():.1f} "
            f"max {moved.max():.1f}",
            flush=True,
        )

    for value in args.values:
        configure(value)
        measure(f"{args.mode} {value:g}")
    env.close()
