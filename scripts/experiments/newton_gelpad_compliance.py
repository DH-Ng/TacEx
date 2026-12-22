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
  hydroelastic Newton's SDF-based hydroelastic contacts between the gelpads and the held part (``--partners``), all
               other contacts stay point contacts. An SDF is built for these meshes before the model is finalized.
               Values: stiffness ``kh`` of the gelpads [N/m^3], larger is stiffer. It replaces the solref time
               constant; friction and contact priority are set as in ``solref``. The part has ``--partner_kh``.

With ``--screw TURNS`` (nut threading) the grasp test is replaced by a scripted threading test: the nut starts centred
above the bolt, is lowered until it rests on the thread and is then screwed with
:class:`~tacex_tasks.assembly.utils.screw_motion.ScrewMotion`. Reported: how far the nut turned and went down, compared to
the thread pitch.

Examples:
    OMNI_KIT_ACCEPT_EULA=YES uv run --no-sync python scripts/experiments/newton_gelpad_compliance.py --viz none \\
        --task TacEx-Assembly-NutThread-Franka-Tactile-v0 --mode solref --values 0.015 0.02 0.03
    OMNI_KIT_ACCEPT_EULA=YES uv run --no-sync python scripts/experiments/newton_gelpad_compliance.py --viz none \\
        --mode force_space --values 1e3 3e3 1e4 --zeta 1.0
    OMNI_KIT_ACCEPT_EULA=YES uv run --no-sync python scripts/experiments/newton_gelpad_compliance.py --viz none \\
        --mode hydroelastic --values 1e11 3e11 1e12
    OMNI_KIT_ACCEPT_EULA=YES uv run --no-sync python scripts/experiments/newton_gelpad_compliance.py --viz none \\
        --task TacEx-Assembly-NutThread-Franka-Tactile-v0 --mode hydroelastic --values 3e11 --screw 1

Takes about 2 min per task with the default 16 envs. Needs Isaac Sim, since the sensors are rendered.
"""

import argparse
import re
import sys
import time

import torch

from isaaclab.app import add_launcher_args, launch_simulation

from isaaclab_tasks.utils import resolve_task_config, setup_preset_cli

import tacex_tasks  # noqa: F401  (registers the tasks)

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--task", default="TacEx-Assembly-PegInsert-Franka-Tactile-v0")
parser.add_argument("--mode", choices=["solref", "force_space", "hydroelastic"], default="solref")
parser.add_argument("--values", type=float, nargs="+", default=None, help="Sweep values (default depends on the mode).")
parser.add_argument("--friction", type=float, default=1.5, help="Friction of the gelpads (solref, hydroelastic).")
parser.add_argument("--zeta", type=float, default=1.0, help="Damping ratio, kd = zeta * 2 * sqrt(ke) (force_space).")
parser.add_argument("--pads_only", action="store_true", help="force_space: only the gelpad shapes.")
parser.add_argument("--partners", default="ROD_8MM|NUT_M16|MEDIUM_GEAR", help="hydroelastic: regex of the part shapes.")
parser.add_argument("--partner_kh", type=float, default=1e13, help="hydroelastic: stiffness kh of the part [N/m^3].")
parser.add_argument("--sdf_resolution", type=int, default=128, help="hydroelastic: SDF voxels along the longest axis.")
parser.add_argument("--screw", type=float, default=None, metavar="TURNS", help="Nut: scripted threading test.")
parser.add_argument("--num_envs", type=int, default=16)
parser.add_argument("--warmup_steps", type=int, default=15, help="Steps with zero action, the gripper closes.")
parser.add_argument("--move_steps", type=int, default=60, help="Steps with random actions.")
add_launcher_args(parser)
args, hydra_args = setup_preset_cli(parser)
if not any(a.startswith("physics=") for a in hydra_args):
    hydra_args.append("physics=newton_mjwarp")
sys.argv = [sys.argv[0], *hydra_args]
if args.values is None:
    args.values = {
        "solref": [0.015, 0.02, 0.03],
        "force_space": [1e3, 3e3, 1e4, 3e4, 1e5],
        "hydroelastic": [1e11, 3e11, 1e12],
    }[args.mode]

cfg, _ = resolve_task_config(args.task, "rsl_rl_cfg_entry_point")
cfg.scene.num_envs = args.num_envs
cfg.events.reset_strategies.params["state_table_size"] = 64  # a small reset bank, the default takes minutes
cfg.log_dir = "/tmp/newton_gelpad_compliance"
if args.mode == "hydroelastic":
    from isaaclab_newton.physics.newton_collision_cfg import HydroelasticSDFCfg

    cfg.sim.physics.collision_cfg.sdf_hydroelastic_config = HydroelasticSDFCfg()
    # a contact surface has many more contacts than the preset has room for, MuJoCo-Warp then drops some
    cfg.sim.physics.solver_cfg.nconmax = 1000  # per env
    cfg.sim.physics.solver_cfg.njmax = 5000  # constraint rows per env, 4 per contact with the pyramidal cone

if args.screw is not None:
    reset = cfg.events.reset_strategies.params["reset_term"].params["terms"]
    pose = reset["reset_end_effector"].params["pose_range_b"]
    pose["x"] = pose["y"] = (0.0, 0.0)  # nut on the bolt axis
    pose["yaw"] = (2.5, 2.5)  # leaves the wrist most of a turn clockwise
    reset["reset_held_asset"].params["position_range"] = {}
    cfg.episode_length_s = 1.0e4  # one episode for lowering and screwing
    for name in ("success", "oob", "abnormal", "wrist_limit"):
        if hasattr(cfg.terminations, name):
            setattr(cfg.terminations, name, None)

with launch_simulation(cfg, args):
    import gymnasium as gym
    import numpy as np
    import warp as wp
    from isaaclab_newton.physics import NewtonManager

    from tacex_tasks.assembly.mdp import set_gelpad_compliance
    from tacex_tasks.assembly.mdp.tactile import part_keypoints
    from tacex_tasks.assembly.utils.screw_motion import M16_PITCH, PULL, TURN, ScrewMotion, wrap, yaw_of

    def make_hydroelastic(builder) -> None:
        """Flag the gelpad and held part shapes as hydroelastic and build their SDFs."""
        from newton import ShapeFlags

        chosen = set()
        for i, label in enumerate(builder.shape_label):
            collides = builder.shape_flags[i] & ShapeFlags.COLLIDE_SHAPES
            if not collides or not re.search(f"gelpad|{args.partners}", label):
                continue
            mesh = builder.shape_source[i]
            if mesh.sdf is None:  # shared between the envs
                reach = builder.shape_margin[i] + builder.shape_gap[i]
                mesh.build_sdf(
                    max_resolution=args.sdf_resolution,
                    narrow_band_range=(-0.005, 0.005),
                    margin=reach,
                    scale=tuple(builder.shape_scale[i]),
                )
            builder.shape_flags[i] |= ShapeFlags.HYDROELASTIC
            builder.shape_material_kh[i] = args.values[0] if "gelpad" in label else args.partner_kh
            chosen.add((label.split("/env_")[-1].split("/", 1)[-1], mesh.is_watertight))
        for label, watertight in sorted(chosen):
            print(f"HYDROELASTIC {label} watertight={watertight}", flush=True)

    if args.mode == "hydroelastic":
        prepare = NewtonManager._prepare_builder_for_finalize.__func__

        def prepare_hydroelastic(cls, builder) -> None:
            prepare(cls, builder)
            make_hydroelastic(builder)

        NewtonManager._prepare_builder_for_finalize = classmethod(prepare_hydroelastic)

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
        if args.mode == "hydroelastic":
            # friction and priority of the pads; the contact stiffness from kh overrides their solref
            env.cfg.task.gelpad_friction = args.friction
            env._gelpad_model_id = None
            set_gelpad_compliance(env, None)
            kh = model.shape_material_kh.numpy().copy()
            kh[pads] = value
            write(model.shape_material_kh, kh)  # read by the collision pipeline in every step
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
            tic = time.perf_counter()
            for _ in range(args.move_steps):
                env.step(2 * torch.rand_like(zero) - 1)
            fps = args.move_steps * env.num_envs / (time.perf_counter() - tic)
        moved = (part_keypoints(env) - start).norm(dim=-1).amax(-1)[env.episode_length_buf > args.move_steps]
        depth = sensor.indentation_depth
        print(
            f"RESULT {args.task.split('-')[2]} {label}: indentation mm median {depth.median():.2f} "
            f"min {depth.min():.2f} max {depth.max():.2f}, part moved mm median {moved.median():.1f} "
            f"max {moved.max():.1f}, env steps/s {fps:.0f}",
            flush=True,
        )

    def screw(label: str) -> None:
        term = env.action_manager.get_term("arm_action")
        robot = env.scene["robot"]
        fingers = robot.find_joints("panda_finger_.*")[0]
        wrist = robot.find_joints("panda_joint7")[0][0]
        context = env.termination_manager.get_term_cfg("progress_context").func
        term.cfg.unidirectional_yaw = False  # regrasps turn back

        def part_height():
            return context.held_asset_offset.apply(context.held_asset)[0][:, 2].clone()

        def step(action, gripper_open) -> None:
            padded = torch.zeros(env.num_envs, term.action_dim, device=env.device)
            padded[:, :6] = action
            target = torch.where(gripper_open.unsqueeze(1), 0.02, grasp_target)
            robot.set_joint_position_target_index(target=target, joint_ids=fingers)
            env.step(padded)

        def new_motion():
            return ScrewMotion(
                *term.tracker.ee_pose_b,
                tuple(robot.data.joint_pos_limits.torch[0, wrist].tolist()),
                step_dt=env.step_dt,
                position_scale=term.cfg.position_scale,
                rotation_scale=term.cfg.rotation_scale,
                turns=args.screw,
            )

        with torch.inference_mode():
            env.reset()
            closed = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
            for _ in range(args.warmup_steps):
                env.step(zero)
            grasp_target = robot.data.joint_pos_target.torch[:, fingers].clone()  # what the task holds the part with
            print(
                f"finger target {grasp_target[0].tolist()}, width {robot.data.joint_pos.torch[0, fingers].tolist()}, "
                f"indentation mm {sensor.indentation_depth.median():.2f}",
                flush=True,
            )
            # lower until the nut rests on the thread
            motion = new_motion()
            for _ in range(200):
                pos, quat = term.tracker.ee_pose_b
                target = motion.start_pos.clone()
                target[:, 2] = pos[:, 2] - 0.001
                step(motion._action(pos, quat, target, torch.zeros_like(pos[:, 0])), closed)
            motion = new_motion()
            start = part_height()
            start_above = context.z_distance.clone()
            previous = yaw_of(context.held_asset.data.root_quat_w.torch)
            turned = torch.zeros_like(start)
            end = start.clone()  # height when the turning of an env ended
            depth = torch.zeros_like(start)  # indentation in the last step with turning
            for _ in range(round(args.screw * 2000) + 1000):
                current = yaw_of(context.held_asset.data.root_quat_w.torch)
                height = part_height()
                action, gripper_open = motion.step(*term.tracker.ee_pose_b, robot.data.joint_pos.torch[:, wrist])
                # ScrewMotion pulls upwards at the end, which is not part of this measurement
                screwing = motion.phase < PULL
                turned -= torch.where(screwing, wrap(current - previous), 0.0)
                end = torch.where(screwing, height, end)
                depth = torch.where(motion.phase == TURN, sensor.indentation_depth, depth)
                previous = current
                if not screwing.any():
                    break
                step(action, gripper_open)
        down = (start - end) * 1e3
        expected = turned / (2 * torch.pi) * M16_PITCH * 1e3
        kept = start - part_height() < 0.01
        # the nut followed the thread: turned most of the way, went down by neither much less nor more than the pitch
        threaded = (turned > torch.pi) & (down > 0.3 * expected) & (down < 1.2 * expected)
        ratio = (down / expected)[threaded].median() if threaded.any() else float("nan")
        print(
            f"RESULT screw {label}: nut above assembled before mm median {start_above.median() * 1e3:.2f}, "
            f"turned deg median {torch.rad2deg(turned).median():.0f} min {torch.rad2deg(turned).min():.0f}, "
            f"down mm median {down.median():.2f} (pitch: {expected.median():.2f}), "
            f"threaded {int(threaded.sum())}/{env.num_envs} with {float(ratio):.2f} of the pitch, "
            f"indentation mm median {depth.median():.2f}, "
            f"bottomed out (> 2.4 mm) {int((depth > 2.4).sum())}/{env.num_envs}, "
            f"not dropped {int(kept.sum())}/{env.num_envs}",
            flush=True,
        )

    for value in args.values:
        configure(value)
        if args.screw is None:
            measure(f"{args.mode} {value:g}")
        else:
            screw(f"{args.mode} {value:g}")
    env.close()
