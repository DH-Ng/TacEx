"""Benchmark: Isaac (PhysX) robot with UIPC gelpads vs. a pure UIPC robot, in a gripping task.

A Franka with two GelSight Minis on its gripper (UIPC gelpads) grips a 30 mm cube and lifts it. Compared:

- setups (``--attachments``): PhysX robot with ``carrier`` (gel stitched to a UIPC affine body moved by the robot,
  ``UipcIsaacCarrierAttachments``) or ``soft_position`` (soft position constraint on the gel vertices,
  ``UipcIsaacAttachments``) attachments, vs. ``pure_uipc`` (``UipcRobot``: robot, joint drives and
  gels in UIPC, gels stitched to the links; two-way coupled by the solver; finger drives with the stiffness of the
  PhysX finger actuators, but without their damping and force limit; stiff arm drives).
  Optional (not run by default): ``carrier_vertex``, the carrier with the vertex stitch (``stitch_type="vertex"``)
- couplings (``--couplings``, PhysX setups only): ``none`` (default, one-way) or ``explicit`` (``UipcIsaacCoupling``,
  the gel forces are applied to the PhysX robot)
- objects: ``rigid`` (UIPC affine body) vs. ``soft`` (UIPC FEM body, StableNeoHookean, ``--soft_youngs_modulus``)

The scene: the cube rests on the UIPC ground 5 cm below the open gripper. 
Phases: 
- settle (the robot moves smoothly from the zero joint configuration, in which the gelpads are authored in USD, to its start pose; the gels
follow without jumping, which would knock the cube away) 
- approach (descend 5 cm, differential IK) 
- close -> hold on the ground 
- lift 5 cm -> hold in the air.

Every (attachment, coupling, object) runs in a fresh Isaac Sim process. Measured per run:

- runtime per step (physics + UIPC): mean / p95 / max, overall and per phase; share of the UIPC step; time of the
  whole control loop (incl. IK and state updates); setup time
- tracking: distance of the TCP from its commanded position (computed from each robot's own state)
- grasp: object lifted (object rise / gripper rise), slip of the object relative to the gripper during lift and
  hold [mm]
- attachment: max displacement of the gel undersides relative to their sensor case under load (they are bonded to the
  sensor and ideally should not move), max attachment error (attached gel vertices vs. their targets), max carrier error
  (carrier vs. the case pose it was given)
- forces (hold phases): mean and temporal std of the load of each gelpad on its case (contact force plus weight, the
  same for all setups; ``pure_uipc`` is a second simulation to compare with, not a ground truth), std
  of the force applied by the coupling, and the finger gap
- force balance (second half of ``hold_air``): coupled runs: finger spring force vs. gel force along the gripping
  direction (they have to agree at rest); finger speed reported by PhysX (should be ~0)

Usage (Isaac Lab python):
    python scripts/benchmarking/benchmark_uipc_attachment.py
    python scripts/benchmarking/benchmark_uipc_attachment.py --attachments carrier --objects soft
    # compare attachments and couplings
    python scripts/benchmarking/benchmark_uipc_attachment.py --attachments carrier carrier_vertex soft_position \
        --couplings none explicit
    # watch one run live (GUI; carrier body shown in orange; timings not representative, no result files)
    python scripts/benchmarking/benchmark_uipc_attachment.py --debug_vis \
        --attachments carrier --objects soft

Results: ``scripts/benchmarking/tactile_sim_performance/logs/uipc_attachment/<timestamp>/``
(results.csv, results.json, summary.md, runs/*.log).
"""

from __future__ import annotations

import argparse
import contextlib
import datetime
import itertools
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

ATTACHMENTS = ["carrier", "soft_position", "pure_uipc"]  # run by default
EXTRA_ATTACHMENTS = ["carrier_vertex"]
COUPLINGS = ["none", "explicit"]
OBJECTS = ["rigid", "soft"]

DT = 0.01
CUBE_SIZE = 0.03
APPROACH_HEIGHT = 0.05
# Gel contact surfaces of the open gripper in the robot's start pose (from the case poses): centered at
# (0.4878, 0, 0.3615), lower gel edges at ~0.344. After the approach, the cube sits 8 mm below the gel centers, so
# the gels clear the ground (which would otherwise hold them back by friction) and still cover the cube's upper part.
CUBE_CENTER = (0.4878, 0.0, 0.3535 - APPROACH_HEIGHT)
GROUND_Z = CUBE_CENTER[2] - CUBE_SIZE / 2 - 5e-4  # gap: UIPC rejects initial contact with the ground
FINGER_OPEN = 0.04
FINGER_CLOSED = 0.012  # contact at ~0.0147 (30 mm cube, 80.4 mm gel gap) -> ~2.7 mm squeeze per finger
LIFT_HEIGHT = 0.05
SETTLE_MOVE_STEPS = 40  # of the settle phase: zero joint config -> start pose; the rest holds
PHASES = [("settle", 60), ("approach", 50), ("close", 40), ("hold_ground", 10), ("lift", 60), ("hold_air", 40)]
GEL_PRIMS = {"left": "/World/Robot/gsmini_gelpad_left", "right": "/World/Robot/gsmini_gelpad_right"}
CASE_BODIES = {"left": "gelsight_mini_case_left", "right": "gelsight_mini_case_right"}
UNDERSIDE_Z = 0.02425  # case frame: gel underside at 24 mm (contact face up to 28 mm)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--attachments", nargs="+", default=ATTACHMENTS, choices=ATTACHMENTS + EXTRA_ATTACHMENTS)
    parser.add_argument("--couplings", nargs="+", default=["none"], choices=COUPLINGS, help="Not for pure_uipc.")
    parser.add_argument("--smoothing", type=float, default=0.3, help="explicit: UipcIsaacCouplingCfg.smoothing.")
    parser.add_argument("--objects", nargs="+", default=OBJECTS, choices=OBJECTS)
    parser.add_argument("--soft_youngs_modulus", type=float, default=0.05, help="Soft cube Young's modulus [MPa].")
    parser.add_argument(
        "--gel_youngs_modulus",
        type=float,
        default=0.15,
        help="Gelpad Young's modulus [MPa]. A real GelSight Mini gel is likely ~0.1-0.4.",
    )
    parser.add_argument(
        "--soft_strength_ratio",
        type=float,
        default=3000.0,
        help="soft_position: constraint_strength_ratio (for dt = 10 ms). Too low (e.g. 100) lets the gel slide.",
    )
    parser.add_argument("--repeats", type=int, default=1, help="Runs per configuration.")
    parser.add_argument(
        "--joint_strength_ratio", type=float, default=100.0, help="pure_uipc: UipcRobotCfg.joint_strength_ratio."
    )
    parser.add_argument("--timeout", type=int, default=1800, help="Seconds per run before it is killed.")
    parser.add_argument("--out_dir", type=str, default=None)
    parser.add_argument(
        "--debug_vis",
        action="store_true",
        help="Watch one run live in the GUI (one value of --attachments, --couplings and --objects); no results.",
    )
    # worker mode (internal)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--attachment", type=str, help=argparse.SUPPRESS)
    parser.add_argument("--object", type=str, help=argparse.SUPPRESS)
    parser.add_argument("--coupling", type=str, default="none", help=argparse.SUPPRESS)
    parser.add_argument("--result", type=str, help=argparse.SUPPRESS)
    return parser.parse_args()


"""
Worker: one (attachment, coupling, object) run in its own Isaac Sim process.
"""

_SIMULATION = contextlib.ExitStack()
"""Holds the launched app of a worker process (closing on function return would end it early)."""


def run_worker(args):
    from isaaclab.app import launch_simulation

    _SIMULATION.enter_context(launch_simulation(None, {"headless": not args.debug_vis, "enable_cameras": True}))  # cameras: loads omni.ui (tacex_uipc)
    import omni.kit.app

    simulation_app = omni.kit.app.get_app()

    import numpy as np
    import torch

    import isaaclab.sim as sim_utils
    import isaaclab.utils.math as math_utils
    from isaaclab.assets import AssetBaseCfg

    from tacex import TacExRobot, TacExRobotCfg
    from tacex_assets.robots.franka.franka_gsmini_gripper_uipc import FRANKA_PANDA_ARM_GSMINI_GRIPPER_HIGH_PD_UIPC_CFG
    from tacex_uipc import UipcSim, UipcSimCfg
    from tacex_uipc.objects import (
        UipcDeformableObject,
        UipcDeformableObjectCfg,
        UipcIsaacAttachmentsCfg,
        UipcRigidObject,
        UipcRigidObjectCfg,
    )
    from tacex_uipc.objects.constraints.uipc_carrier_attachment import (
        UipcIsaacCarrierAttachments,
        UipcIsaacCarrierAttachmentsCfg,
    )
    from tacex_uipc.objects.constraints.reaction import contact_forces, lumped_vertex_masses
    from tacex_uipc.objects.robot import UipcRobot, UipcRobotCfg
    from tacex_uipc.sim import UipcIsaacCoupling, UipcIsaacCouplingCfg
    from tacex_uipc.utils import TetMeshCfg

    pure = args.attachment == "pure_uipc"
    carrier = args.attachment.startswith("carrier")
    result = {"attachment": args.attachment, "coupling": args.coupling, "object": args.object, "status": "ok"}
    try:
        t_setup = time.perf_counter()
        # external forces in every solver iteration: needed for correct coupling forces, see `UipcIsaacCoupling`
        physx_cfg = sim_utils.PhysxCfg(enable_external_forces_every_iteration=True)
        sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=DT, device="cuda", physx=physx_cfg))
        uipc_sim = UipcSim(
            UipcSimCfg(
                dt=DT,
                ground_height=GROUND_Z,
                contact=UipcSimCfg.Contact(d_hat=1e-4, default_friction_ratio=0.95),
                update_render_meshes=args.debug_vis,  # show the UIPC meshes (gels, cube) in the GUI
            )
        )
        # time of the uipc step alone (wrapped before `setup_sim` registers it as physics callback)
        uipc_times = []
        uipc_step = uipc_sim.step
        carriers = []  # carrier attachments, for their tracking error
        carrier_errors = []

        def timed_uipc_step(dt=0):
            torch.cuda.synchronize()
            t = time.perf_counter()
            uipc_step(dt)
            torch.cuda.synchronize()
            uipc_times.append(time.perf_counter() - t)
            for att in carriers:  # outside of the timing: carrier vs. the case pose of this step
                T = np.asarray(att.carrier_slot.geometry().transforms().view())[0]
                points = att.attachment_points_init_pos @ T[:3, :3].T + T[:3, 3]
                carrier_errors.append(float(np.linalg.norm(points - att.aim_positions(), axis=1).max()))

        uipc_sim.step = timed_uipc_step

        if pure:
            asset = FRANKA_PANDA_ARM_GSMINI_GRIPPER_HIGH_PD_UIPC_CFG
            robot = UipcRobot(
                UipcRobotCfg(
                    prim_path="/World/Robot",
                    usd_path=asset.spawn.usd_path,
                    init_joint_pos=asset.init_state.joint_pos,
                    max_joint_velocity={"panda_joint.*": 2.5, "panda_finger.*": 0.2},
                    joint_strength_ratio=args.joint_strength_ratio,
                    # compliant like the PhysX fingers; the default stiff drives would crush the gels (no force limit)
                    joint_stiffness={"panda_finger.*": asset.actuators["panda_hand"].stiffness},
                    update_visuals=args.debug_vis,
                ),
                uipc_sim,
            )
        else:
            robot = TacExRobot(
                TacExRobotCfg.from_articulation_cfg(
                    FRANKA_PANDA_ARM_GSMINI_GRIPPER_HIGH_PD_UIPC_CFG,
                    prim_path="/World/Robot",
                    ik_body_name="TCP",
                    ik_joint_names=["panda_joint[1-7]"],
                )
            )

        # -- UIPC gelpads (attachment: soft position constraint on the gel, or carrier created after all objects)
        gel_mesh_cfg = TetMeshCfg(stop_quality=8, max_its=100, edge_length_r=1 / 20)
        gels = {}
        for side, prim in GEL_PRIMS.items():
            cfg = UipcDeformableObjectCfg(
                prim_path=prim,
                mesh_cfg=gel_mesh_cfg,
                constitution_cfg=UipcDeformableObjectCfg.StableNeoHookeanCfg(youngs_modulus=args.gel_youngs_modulus),
            )
            if args.attachment == "soft_position":
                cfg = cfg.replace(
                    constraint_cfg=UipcIsaacAttachmentsCfg(
                        constraint_strength_ratio=args.soft_strength_ratio,
                        body_name=CASE_BODIES[side],
                        isaaclab_rigid_body_prim_path="/World/Robot",
                    )
                )
            gels[side] = UipcDeformableObject(cfg)

        # -- cube on the UIPC ground at gripper height
        cube_color = (0.15, 0.35, 0.8) if args.object == "rigid" else (0.2, 0.65, 0.3)  # blue: rigid, green: soft
        cube_spawn = sim_utils.MeshCuboidCfg(
            size=(CUBE_SIZE,) * 3, visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=cube_color)
        )
        cube_init = AssetBaseCfg.InitialStateCfg(pos=CUBE_CENTER)
        cube_mesh_cfg = TetMeshCfg(stop_quality=8, max_its=100, edge_length_r=1 / 10)
        if args.object == "rigid":
            cube = UipcRigidObject(
                UipcRigidObjectCfg(
                    prim_path="/World/Cube", spawn=cube_spawn, init_state=cube_init, mesh_cfg=cube_mesh_cfg,
                    constitution_cfg=UipcRigidObjectCfg.AffineBodyConstitutionCfg(),
                ),
            )  # fmt: skip
        else:
            cube = UipcDeformableObject(
                UipcDeformableObjectCfg(
                    prim_path="/World/Cube", spawn=cube_spawn, init_state=cube_init, mesh_cfg=cube_mesh_cfg,
                    constitution_cfg=UipcDeformableObjectCfg.StableNeoHookeanCfg(youngs_modulus=args.soft_youngs_modulus),
                ),
            )  # fmt: skip

        # -- attachments
        attachments = {}
        for side, gel in gels.items():
            if pure:
                attachments[side] = robot.attach(gel, CASE_BODIES[side])
            elif args.attachment == "soft_position":
                gel.constraint.isaaclab_rigid_object = robot
                attachments[side] = gel.constraint
            else:  # carrier: created after all other UIPC objects
                attachments[side] = UipcIsaacCarrierAttachments(
                    UipcIsaacCarrierAttachmentsCfg(
                        isaaclab_rigid_body_prim_path="/World/Robot", body_name=CASE_BODIES[side], debug_vis=args.debug_vis,
                        stitch_type="vertex_triangle" if args.attachment == "carrier" else "vertex",
                    ),
                    gel, robot,
                )  # fmt: skip

        coupling = None
        if not pure and args.coupling == "explicit":
            coupling_cfg = UipcIsaacCouplingCfg(smoothing=args.smoothing)
            coupling = UipcIsaacCoupling(uipc_sim, list(attachments.values()), coupling_cfg)

        if args.debug_vis:
            # visuals only: Isaac's default ground at the robot base, a table block up to the UIPC ground (which is
            # what the cube rests on), soft grey lighting
            sim_utils.GroundPlaneCfg().func("/World/defaultGroundPlane", sim_utils.GroundPlaneCfg())
            table = sim_utils.MeshCuboidCfg(
                size=(0.3, 0.4, GROUND_Z),
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.35, 0.3, 0.25), roughness=0.8),
            )
            table.func("/World/Table", table, translation=(CUBE_CENTER[0], 0.0, GROUND_Z / 2))
            dome = sim_utils.DomeLightCfg(intensity=800.0, color=(0.75, 0.75, 0.75))
            dome.func("/World/DebugVisDomeLight", dome)
            sun = sim_utils.DistantLightCfg(intensity=1500.0, color=(1.0, 0.97, 0.9), angle=1.0)
            sun.func("/World/DebugVisSunLight", sun, orientation=(0.88, 0.25, 0.35, 0.2))

        uipc_sim.setup_sim()
        sim.reset()
        if carrier:
            carriers.extend(attachments.values())
        if args.debug_vis:
            sim.set_camera_view(eye=(0.8, -0.32, 0.47), target=(CUBE_CENTER[0], 0.0, CUBE_CENTER[2] + 0.02))
        # start in the zero arm configuration (gelpads' USD pose), fingers open; settle moves to the start pose
        joint_pos = robot.data.default_joint_pos.clone()
        arm_ids = robot.find_joints("panda_joint[1-7]")[0]
        q_start = joint_pos[:, arm_ids].clone()
        joint_pos[:, arm_ids] = 0.0
        robot.write_joint_state_to_sim(joint_pos, robot.data.default_joint_vel.clone())
        result["setup_s"] = time.perf_counter() - t_setup

        # -- control: differential IK for the arm (TCP), position targets for the fingers
        tcp_id = robot.find_bodies("TCP")[0][0]
        finger_ids = robot.find_joints("panda_finger_joint.*")[0]
        case_ids = {side: robot.find_bodies(name)[0][0] for side, name in CASE_BODIES.items()}

        def tcp_pose():
            return robot.data.body_pos_w[:, tcp_id].clone(), robot.data.body_quat_w[:, tcp_id].clone()

        def case_frame(points_w: np.ndarray, side: str) -> np.ndarray:
            pos = robot.data.body_pos_w[0, case_ids[side]].cpu().numpy()
            R = math_utils.matrix_from_quat(robot.data.body_quat_w[0, case_ids[side]][None])[0].cpu().numpy()
            return (points_w - pos) @ R

        def attachment_error(side: str) -> float:
            att = attachments[side]
            nodes = gels[side]._data.nodal_pos_w.reshape(-1, 3).cpu().numpy()
            idx = np.asarray(att.attachment_points_idx)
            target = att.aim_positions() if callable(att.aim_positions) else att.aim_positions
            return float(np.linalg.norm(nodes[idx] - target, axis=1).max())

        gel_weights = {}

        def gel_force(side: str) -> np.ndarray:
            """Contact force plus weight of a gelpad (world), i.e. the load on its case. Same measure for all setups."""
            gel = gels[side]
            if side not in gel_weights:
                mass = lumped_vertex_masses(gel.uipc_meshes[0], gel.cfg.mass_density).sum()
                gel_weights[side] = mass * np.asarray(uipc_sim.cfg.gravity, dtype=np.float64)
            offset = int(np.asarray(gel.global_vertex_offset).reshape(-1)[0])
            contact = contact_forces(uipc_sim)[offset : offset + gel.uipc_meshes[0].vertices().size()]
            return contact.sum(axis=0) + gel_weights[side]

        def finger_balance(forces: list[np.ndarray]) -> float:
            """How far the fingers are from a static force balance [N]: finger spring force vs. the gel force along the
            gripping direction (z of the case), largest of both fingers. Only meaningful for a coupled robot at rest."""
            kp = robot.root_physx_view.get_dof_stiffnesses()[0, finger_ids].numpy()
            q = robot.data.joint_pos[0, finger_ids].cpu().numpy()
            errors = []
            for i, (side, force) in enumerate(zip(gels, forces)):  # left, right: the order of the finger joints
                R = math_utils.matrix_from_quat(robot.data.body_quat_w[0, case_ids[side]][None])[0].cpu().numpy()
                errors.append(abs(kp[i] * (q[i] - finger_target) - abs(float(force @ R[:, 2]))))
            return float(max(errors))

        def object_pos() -> np.ndarray:
            return cube.data.root_pos_w[0].cpu().numpy().copy()

        steps = []
        ref_case = {}  # gel surfaces in the case frame at the end of settling (no contact yet)
        tcp0_pos, tcp0_quat = None, None  # TCP pose at the start of the approach
        finger_target = FINGER_OPEN
        for phase, n in PHASES:
            if args.debug_vis:
                print(f"[debug_vis] phase: {phase} ({n} steps)")
            for k in range(n):
                t_control = time.perf_counter()
                # targets
                if phase == "settle":
                    a = min(1.0, (k + 1) / SETTLE_MOVE_STEPS)
                    joint_pos[:, arm_ids] = q_start * (0.5 - 0.5 * np.cos(np.pi * a))  # smooth ramp
                    # kinematic: the joint drives are too slow for this move; the gels follow in UIPC
                    robot.write_joint_state_to_sim(joint_pos, torch.zeros_like(joint_pos))
                if phase == "close":
                    finger_target = FINGER_OPEN + (FINGER_CLOSED - FINGER_OPEN) * (k + 1) / n
                if phase != "settle":
                    if tcp0_pos is None:
                        tcp0_pos, tcp0_quat = tcp_pose()
                    dz = {
                        "approach": -APPROACH_HEIGHT * (k + 1) / n,
                        "lift": -APPROACH_HEIGHT + LIFT_HEIGHT * (k + 1) / n,
                        "hold_air": -APPROACH_HEIGHT + LIFT_HEIGHT,
                    }.get(phase, -APPROACH_HEIGHT)
                    root = robot.data.root_pose_w
                    target_b = math_utils.subtract_frame_transforms(
                        root[:, :3], root[:, 3:7], tcp0_pos + torch.tensor([[0.0, 0.0, dz]], device="cuda"), tcp0_quat
                    )
                    # arm joint targets are computed by IK in robot.write_data_to_sim()
                    robot.set_ee_pose_target(*target_b)
                joint_pos[:, finger_ids] = finger_target
                if phase == "settle":
                    robot.set_joint_position_target(joint_pos)
                else:
                    # only the fingers: the arm joint targets come from IK (set_ee_pose_target)
                    robot.set_joint_position_target(joint_pos[:, finger_ids], joint_ids=finger_ids)
                robot.write_data_to_sim()
                torch.cuda.synchronize()
                control_s = time.perf_counter() - t_control

                # step (physics + UIPC via physics callback)
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                sim.step(render=args.debug_vis)
                torch.cuda.synchronize()
                step_s = time.perf_counter() - t0

                t0 = time.perf_counter()
                robot.update(DT)
                for gel in gels.values():
                    gel.update(DT)
                cube.update(DT)
                torch.cuda.synchronize()
                loop_s = control_s + step_s + time.perf_counter() - t0

                rec = {"phase": phase, "step_s": step_s, "loop_s": loop_s, "uipc_s": uipc_times[-1],
                       "object": object_pos(), "tcp": tcp_pose()[0][0].cpu().numpy()}  # fmt: skip
                if phase != "settle":
                    commanded = tcp0_pos[0].cpu().numpy() + np.array([0.0, 0.0, dz])
                    rec["tcp_err"] = float(np.linalg.norm(rec["tcp"] - commanded))
                for side, gel in gels.items():
                    rec[f"gel_min_z_{side}"] = float(gel._data.surf_nodal_pos_w.reshape(-1, 3)[:, 2].min())
                    surf = case_frame(gel._data.surf_nodal_pos_w.reshape(-1, 3).cpu().numpy(), side)
                    if phase == "settle" and k == n - 1:
                        ref_case[side] = surf
                    if side in ref_case and phase != "settle":
                        under = ref_case[side][:, 2] < UNDERSIDE_Z
                        rec[f"underside_{side}"] = float(
                            np.linalg.norm(surf[under] - ref_case[side][under], axis=1).max()
                        )
                    rec[f"att_err_{side}"] = attachment_error(side)
                rec["finger_gap"] = float(2.0 * robot.data.joint_pos[0, finger_ids].mean())
                forces = [gel_force(side) for side in gels]
                rec["force"] = [float(np.linalg.norm(force)) for force in forces]
                rec["finger_speed"] = float(robot.data.joint_vel[0, finger_ids].abs().max())  # as reported by PhysX
                if coupling is not None:
                    rec["balance_err"] = finger_balance(forces)
                if carrier_errors:  # of the last UIPC step, one per carrier
                    rec["carrier_err"] = max(carrier_errors[-len(carriers) :])
                if coupling is not None:
                    rec["applied_force"] = np.linalg.norm(coupling.wrenches[:, :3], axis=1).tolist()
                steps.append(rec)

        # -- metrics
        def phase_steps(*names):
            return [s for s in steps if s["phase"] in names]

        loaded = phase_steps("close", "hold_ground", "lift", "hold_air")
        # runtime over the grasp; settling (robot moving to its start pose) is reported separately
        step_ms = np.array([s["step_s"] for s in loaded]) * 1e3
        lift_start = phase_steps("lift")[0]
        end = steps[-1]
        tcp_rise = end["tcp"][2] - lift_start["tcp"][2]
        obj_rise = end["object"][2] - lift_start["object"][2]
        rel0 = lift_start["object"] - lift_start["tcp"]
        slip = np.linalg.norm((end["object"] - end["tcp"]) - rel0)

        def hold_stats(key):
            """Mean and temporal std over the hold phases, averaged over the sides."""
            values = [np.array([s[key] for s in phase_steps(p)]) for p in ("hold_ground", "hold_air")]
            return float(np.mean([v.mean() for v in values])), float(np.mean([v.std(axis=0).mean() for v in values]))

        force_mean, force_std = hold_stats("force")
        rest = phase_steps("hold_air")[len(phase_steps("hold_air")) // 2 :]  # the gripper should be at rest here
        result.update(
            force_hold_mean_N=force_mean,
            force_hold_std_N=force_std,
            applied_force_hold_std_N=None if coupling is None else hold_stats("applied_force")[1],
            finger_gap_hold_mm=hold_stats("finger_gap")[0] * 1e3,
            balance_err_N=None if coupling is None else float(np.mean([s["balance_err"] for s in rest])),
            finger_speed_rest_mm_s=float(np.mean([s["finger_speed"] for s in rest]) * 1e3),
            carrier_err_max_mm=max(s["carrier_err"] for s in loaded) * 1e3 if carriers else None,
            step_ms_mean=float(step_ms.mean()),
            step_ms_p95=float(np.percentile(step_ms, 95)),
            step_ms_max=float(step_ms.max()),
            total_s=float(step_ms.sum() / 1e3),
            uipc_ms_mean=float(np.mean([s["uipc_s"] for s in loaded]) * 1e3),
            loop_ms_mean=float(np.mean([s["loop_s"] for s in loaded]) * 1e3),
            tcp_err_mean_mm=float(np.mean([s["tcp_err"] for s in loaded]) * 1e3),
            tcp_err_end_mm=float(loaded[-1]["tcp_err"] * 1e3),
            **{f"step_ms_mean_{p}": float(np.mean([s["step_s"] for s in phase_steps(p)]) * 1e3) for p, _ in PHASES},
            tcp_rise_mm=float(tcp_rise * 1e3),
            object_rise_mm=float(obj_rise * 1e3),
            lifted=bool(obj_rise > 0.8 * tcp_rise),
            slip_mm=float(slip * 1e3),
            underside_max_mm=float(max(max(s[f"underside_{side}"] for side in gels) for s in loaded) * 1e3),
            attachment_err_max_mm=float(max(max(s[f"att_err_{side}"] for side in gels) for s in loaded) * 1e3),
            # during the grasp, the gels must not touch the ground (< d_hat): it would hold them back
            gel_ground_clearance_mm=float(
                (min(min(s[f"gel_min_z_{side}"] for side in gels) for s in loaded) - GROUND_Z) * 1e3
            ),
        )
        # per-step series (only in runs/<name>.json)
        if args.debug_vis:
            print(
                "[debug_vis] "
                + ", ".join(f"{k}={v:.3g}" if isinstance(v, float) else f"{k}={v}" for k, v in result.items())
            )
            print("[debug_vis] done; holding the last frame until the window is closed (timings include GUI rendering)")
            while simulation_app.is_running():
                sim.render()
        result["series"] = [
            {k: (v.round(5).tolist() if isinstance(v, np.ndarray) else v) for k, v in s.items()} for s in steps
        ]
    except Exception as e:  # report the failure instead of crashing without a result
        import traceback

        result.update(status="error", error=f"{type(e).__name__}: {e}", trace=traceback.format_exc())

    if args.debug_vis and result["status"] != "ok":
        print(result.get("trace"))
    if args.result:
        Path(args.result).write_text(json.dumps(result, indent=2))
    sys.stdout.flush()
    os._exit(0)  # Kit's close() can hang after errors; the process exit frees the GPU


"""
Driver: runs every configuration in its own process, then writes CSV/JSON/summary.
"""

COLUMNS = [
    "attachment", "coupling", "object", "repeat", "status", "uipc_ms_mean", "loop_ms_mean", "tcp_err_mean_mm", "tcp_err_end_mm",
    "step_ms_mean", "step_ms_p95", "step_ms_max", "total_s", "setup_s",
    "step_ms_mean_settle", "step_ms_mean_approach", "step_ms_mean_close", "step_ms_mean_hold_ground", "step_ms_mean_lift",
    "step_ms_mean_hold_air", "lifted", "object_rise_mm", "tcp_rise_mm", "slip_mm", "underside_max_mm",
    "attachment_err_max_mm", "carrier_err_max_mm", "force_hold_mean_N", "force_hold_std_N", "applied_force_hold_std_N",
    "finger_gap_hold_mm", "balance_err_N", "finger_speed_rest_mm_s", "gel_ground_clearance_mm", "error",
]  # fmt: skip


def run_driver(args):
    if args.debug_vis:
        if len(args.attachments) != 1 or len(args.objects) != 1 or len(args.couplings) != 1:
            sys.exit("--debug_vis watches one run: pass exactly one --attachments, --couplings and --objects value.")
        args.attachment, args.object, args.coupling = args.attachments[0], args.objects[0], args.couplings[0]
        run_worker(args)
        return
    out_dir = (
        Path(args.out_dir)
        if args.out_dir
        else Path(__file__).resolve().parent
        / "logs"
        / "uipc_attachment"
        / datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    )
    (out_dir / "runs").mkdir(parents=True, exist_ok=True)

    # pure_uipc is coupled by its solver: it runs once, without a coupling
    setups = [(a, c) for a in args.attachments for c in (["none"] if a == "pure_uipc" else args.couplings)]
    results = []
    for repeat in range(args.repeats):  # interleaved, so that changing GPU load affects all setups alike
        for obj, (attachment, coupling) in itertools.product(args.objects, setups):
            setup = _setup_name({"attachment": attachment, "coupling": coupling})
            name = f"{setup}_{obj}_{repeat}"
            result_file, log_file = out_dir / "runs" / f"{name}.json", out_dir / "runs" / f"{name}.log"
            cmd = [
                sys.executable, os.path.abspath(__file__), "--worker", "--attachment", attachment, "--object", obj,
                "--soft_youngs_modulus", str(args.soft_youngs_modulus), "--result", str(result_file),
                "--gel_youngs_modulus", str(args.gel_youngs_modulus),
                "--soft_strength_ratio", str(args.soft_strength_ratio),
                "--joint_strength_ratio", str(args.joint_strength_ratio),
                "--coupling", coupling, "--smoothing", str(args.smoothing),
            ]  # fmt: skip
            print(f"[{setup:>27} | {obj:>5}] running ...", end=" ", flush=True)
            t0 = time.perf_counter()
            with open(log_file, "w") as log:
                try:
                    subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, timeout=args.timeout)  # SIGKILL
                except subprocess.TimeoutExpired:
                    pass
            if result_file.exists():
                result = json.loads(result_file.read_text())
            else:
                result = {"attachment": attachment, "coupling": coupling, "object": obj, "status": "timeout/crash",
                          "error": f"no result, see {log_file.name}"}  # fmt: skip
            result["wall_s"] = time.perf_counter() - t0
            result["repeat"] = repeat
            results.append(result)
            if result["status"] == "ok":
                print(f"{result['step_ms_mean']:6.1f} ms/step (uipc {result['uipc_ms_mean']:.1f}, loop"
                      f" {result['loop_ms_mean']:.1f}, max {result['step_ms_max']:.0f}), lifted {result['lifted']},"
                      f" slip {result['slip_mm']:.2f} mm, tcp err {result['tcp_err_mean_mm']:.2f} mm,"
                      f" underside {result['underside_max_mm']:.3f} mm")  # fmt: skip
            else:
                print(f"{result['status']}: {result.get('error', '')[:150]}")

    (out_dir / "results.json").write_text(json.dumps({"args": vars(args), "results": results}, indent=2))
    _write_csv(out_dir / "results.csv", results)
    _write_summary(out_dir / "summary.md", args, results)
    print(f"\nResults: {out_dir}")


def _setup_name(run: dict) -> str:
    return run["attachment"] if run["coupling"] == "none" else f"{run['attachment']}+{run['coupling']}"


def _write_csv(path: Path, results: list[dict]):
    import csv

    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(results)


def _write_summary(path: Path, args, results: list[dict]):
    lines = [
        "# UIPC gelpad attachments and couplings (gripping)",
        "",
        f"Franka with two GelSight Minis grips and lifts a {CUBE_SIZE * 1e3:.0f} mm cube ({LIFT_HEIGHT * 1e3:.0f} mm);"
        f" soft cube: StableNeoHookean, E = {args.soft_youngs_modulus} MPa; gels: E = {args.gel_youngs_modulus} MPa;"
        f" soft_position strength ratio {args.soft_strength_ratio:g}. Steps of {DT * 1e3:.0f} ms:"
        f" {', '.join(f'{p} {n}' for p, n in PHASES)}.",
        "",
        "Step time = physics + UIPC per step, over the grasp (close to hold_air; settle only in the per-phase table). Slip = change of the object position relative to the gripper (TCP) during"
        " lift and hold. Underside = max displacement of the gel undersides relative to their sensor case under load"
        " (bonded to the sensor, should stay ~0). Attachment error = attached gel vertices vs. their targets.",
        "",
        "| object | attachment | status | step mean [ms] | p95 | max | total [s] | lifted | object rise [mm] | slip [mm]"
        " | underside [mm] | attachment err [mm] |",
        "|---|---|---|---:|---:|---:|---:|---|---:|---:|---:|---:|",
    ]
    for r in sorted(results, key=lambda r: (r["object"], _setup_name(r))):
        if r["status"] != "ok":
            lines.append(f"| {r['object']} | {_setup_name(r)} | {r['status']} |" + " – |" * 9)
            continue
        lines.append(
            f"| {r['object']} | {_setup_name(r)} | ok | {r['step_ms_mean']:.1f} | {r['step_ms_p95']:.1f} |"
            f" {r['step_ms_max']:.0f} | {r['total_s']:.1f} | {r['lifted']} | {r['object_rise_mm']:.1f} |"
            f" {r['slip_mm']:.2f} | {r['underside_max_mm']:.3f} | {r['attachment_err_max_mm']:.3f} |"
        )
    lines += ["", "Mean step time per phase [ms]:", "", "| object | attachment | " + " | ".join(p for p, _ in PHASES) + " |",
              "|---|---|" + "---:|" * len(PHASES)]  # fmt: skip
    for r in sorted(results, key=lambda r: (r["object"], _setup_name(r))):
        if r["status"] == "ok":
            lines.append(f"| {r['object']} | {_setup_name(r)} | "
                         + " | ".join(f"{r[f'step_ms_mean_{p}']:.1f}" for p, _ in PHASES) + " |")  # fmt: skip
    failed = [r for r in results if r["status"] != "ok"]
    if failed:
        lines += ["", "## Failed runs", ""] + [
            f"- {_setup_name(r)}, {r['object']}: {r.get('error', '')[:300]}" for r in failed
        ]
    lines += [
        "",
        "## Aggregated over repeats (successful runs, median)",
        "",
        "| object | setup | ok runs | step [ms] | uipc [ms] | loop [ms] | lifted | slip [mm] | tcp err mean [mm]"
        " | underside [mm] |",
        "|---|---|---|---:|---:|---:|---|---:|---:|---:|",
    ]
    for obj, setup in sorted({(r["object"], _setup_name(r)) for r in results}):
        runs = [r for r in results if (r["object"], _setup_name(r)) == (obj, setup)]
        ok = [r for r in runs if r["status"] == "ok"]
        if not ok:
            lines.append(f"| {obj} | {setup} | 0/{len(runs)} |" + " – |" * 7)
            continue
        med = lambda key: statistics.median(r[key] for r in ok)  # noqa: B023, E731
        lines.append(
            f"| {obj} | {setup} | {len(ok)}/{len(runs)} | {med('step_ms_mean'):.1f} | {med('uipc_ms_mean'):.1f} |"
            f" {med('loop_ms_mean'):.1f} | {sum(r['lifted'] for r in ok)}/{len(ok)} | {med('slip_mm'):.2f} |"
            f" {med('tcp_err_mean_mm'):.2f} | {med('underside_max_mm'):.3f} |"
        )
    lines += [
        "",
        "## Coupling and forces (successful runs, median; hold phases)",
        "",
        "Balance error (second half of hold_air) = finger spring force vs. gel force along the gripping direction;"
        " large values mean that the coupled run is not at rest or its forces are wrong.",
        "",
        "Force = load of a gelpad on its case (UIPC contact force plus weight, unfiltered); `pure_uipc` has"
        " compliant fingers without damping: a second simulation to compare with, not a ground truth. Std = over time. Applied = force of the coupling. Carrier error = carrier vs. the case pose it was given.",
        "",
        "| object | setup | force [N] | force std [N] | applied std [N] | finger gap [mm] | carrier err max [mm]"
        " | uipc [ms] | balance err [N] | finger speed [mm/s] |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for obj, setup in sorted({(r["object"], _setup_name(r)) for r in results if r["status"] == "ok"}):
        ok = [r for r in results if r["status"] == "ok" and (r["object"], _setup_name(r)) == (obj, setup)]

        def cell(key, fmt):
            values = [r[key] for r in ok if r[key] is not None]
            return format(statistics.median(values), fmt) if values else "–"

        lines.append(
            f"| {obj} | {setup} | {cell('force_hold_mean_N', '.2f')} | {cell('force_hold_std_N', '.3f')} |"
            f" {cell('applied_force_hold_std_N', '.3f')} | {cell('finger_gap_hold_mm', '.2f')} |"
            f" {cell('carrier_err_max_mm', '.2e')} | {cell('uipc_ms_mean', '.1f')} | {cell('balance_err_N', '.2f')} |"
            f" {cell('finger_speed_rest_mm_s', '.2f')} |"
        )
    path.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    cli_args = parse_args()
    if cli_args.worker:
        run_worker(cli_args)
    else:
        run_driver(cli_args)
