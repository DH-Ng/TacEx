"""Compare UIPC -> PhysX coupling: four Frankas with GelSight Mini gelpads grip a UIPC cube side by side.

- ``uipc`` (white marker): ground truth, the robot is simulated in UIPC too (``UipcRobot``). Its fingers have the
  stiffness of the PhysX finger actuators (but no damping and effort limit), its arm drives are stiff.
- ``none`` (red marker): soft position constraint, one-way. The gripper does not feel the cube.
- ``soft`` (green marker): soft position constraint, two-way (``UipcIsaacCoupling``).
- ``carrier`` (blue marker): carrier attachment, two-way.

All robots run the same motion in a loop: approach, close, lift, hold, lower, open, retract. A window (and the
terminal) shows the finger gap and the force of the gelpads on the sensor cases. For ``none`` this force is only
measured, not applied. For ``uipc`` it is the force of the finger drives (equal to the grip force when at rest).

Usage (Isaac Lab python):
    python scripts/demos/coupling/compare_coupling.py
    python scripts/demos/coupling/compare_coupling.py --modes soft carrier --finger_target 0.009 --object soft
    python scripts/demos/coupling/compare_coupling.py --headless --cycles 2 --csv coupling.csv

The carrier coupling is not reliable yet: with all robots it can drop the rigid cube.

Note: all robots share one UIPC solver. Closing much further than the default crushes the cube of the uncoupled robot,
which can crash the solver (run ``--modes uipc soft carrier`` then).
"""

from __future__ import annotations

import argparse
import contextlib

from isaaclab.app import add_launcher_args, launch_simulation

MODES = ["uipc", "none", "soft", "carrier"]

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--modes", nargs="+", default=MODES, choices=MODES)
parser.add_argument("--object", default="rigid", choices=["rigid", "soft"], help="UIPC cube: affine or FEM body.")
parser.add_argument("--soft_youngs_modulus", type=float, default=0.05, help="Soft cube Young's modulus [MPa].")
parser.add_argument(
    "--gel_youngs_modulus",
    type=float,
    default=0.05,
    help="Gelpad Young's modulus [MPa]. The stiffer, the less reliable the carrier coupling.",
)
parser.add_argument(
    "--finger_target",
    type=float,
    default=0.012,
    help="Commanded joint position of the closed fingers [m]. Contact with the cube is at about 0.0147.",
)
parser.add_argument(
    "--dt",
    type=float,
    default=0.005,
    help="Time step of PhysX and UIPC [s]. 0.01 is faster, but the carrier coupling oscillates then.",
)
parser.add_argument("--smoothing", type=float, default=0.3, help="UipcIsaacCouplingCfg.smoothing, in (0, 1].")
parser.add_argument("--cycles", type=int, default=0, help="Number of motion cycles, 0 = until the window is closed.")
parser.add_argument("--csv", type=str, default=None, help="Write the readout of every step to this file.")
add_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.enable_cameras = True  # loads omni.ui (tacex_uipc)

simulation = contextlib.ExitStack()
simulation.enter_context(launch_simulation(None, args_cli))
import omni.kit.app

simulation_app = omni.kit.app.get_app()

import csv
import itertools
import numpy as np
import torch
import traceback

import carb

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
from tacex_uipc.objects.robot import UipcRobot, UipcRobotCfg
from tacex_uipc.sim import UipcIsaacCoupling, UipcIsaacCouplingCfg
from tacex_uipc.utils import TetMeshCfg

# same scene geometry as scripts/benchmarking/benchmark_uipc_attachment.py
DT = args_cli.dt  # physics and UIPC time step have to match for the coupling
CUBE_SIZE = 0.03
APPROACH_HEIGHT = 0.05
CUBE_CENTER = (0.4878, 0.0, 0.3535 - APPROACH_HEIGHT)
GROUND_Z = CUBE_CENTER[2] - CUBE_SIZE / 2 - 5e-4
FINGER_OPEN = 0.04
LIFT_HEIGHT = 0.05
SPACING = 0.8  # distance between the robots along y
SETTLE_DURATION, SETTLE_MOVE_DURATION = 0.6, 0.4  # [s]
# (phase, duration [s], TCP height at the end relative to the start, fingers closed at the end)
CYCLE = [
    ("approach", 0.5, -APPROACH_HEIGHT, False),
    ("close", 0.6, -APPROACH_HEIGHT, True),
    ("lift", 0.6, -APPROACH_HEIGHT + LIFT_HEIGHT, True),
    ("hold", 0.8, -APPROACH_HEIGHT + LIFT_HEIGHT, True),
    ("lower", 0.6, -APPROACH_HEIGHT, True),
    ("open", 0.5, -APPROACH_HEIGHT, False),
    ("retract", 0.5, 0.0, False),
]
SIDES = ["left", "right"]
COLORS = {
    "uipc": (0.85, 0.85, 0.85),
    "none": (0.8, 0.15, 0.1),
    "soft": (0.15, 0.65, 0.2),
    "carrier": (0.15, 0.35, 0.85),
}
LABELS = {
    "uipc": "pure UIPC (ground truth)",
    "none": "no coupling",
    "soft": "soft constraint coupling",
    "carrier": "carrier coupling",
}


class Cell:
    """One robot with its two gelpads and a cube."""

    def __init__(self, mode: str, y: float, uipc_sim: UipcSim):
        self.mode, self.y = mode, y
        path = f"/World/Robot_{mode}"
        asset = FRANKA_PANDA_ARM_GSMINI_GRIPPER_HIGH_PD_UIPC_CFG
        if mode == "uipc":
            self.robot = UipcRobot(
                UipcRobotCfg(
                    prim_path=path,
                    usd_path=asset.spawn.usd_path,
                    init_pos=(0.0, y, 0.0),
                    init_joint_pos=asset.init_state.joint_pos,
                    max_joint_velocity={"panda_joint.*": 2.5, "panda_finger.*": 0.2},
                    joint_stiffness={"panda_finger.*": asset.actuators["panda_hand"].stiffness},
                    ik_body_name="TCP",
                    ik_joint_names=["panda_joint[1-7]"],
                ),
                uipc_sim,
            )
        else:
            self.robot = TacExRobot(
                TacExRobotCfg.from_articulation_cfg(
                    asset.replace(init_state=asset.init_state.replace(pos=(0.0, y, 0.0))),
                    prim_path=path,
                    ik_body_name="TCP",
                    ik_joint_names=["panda_joint[1-7]"],
                )
            )

        gel_mesh_cfg = TetMeshCfg(stop_quality=8, max_its=100, edge_length_r=1 / 20)
        self.gels = {}
        for side in SIDES:
            cfg = UipcDeformableObjectCfg(
                prim_path=f"{path}/gsmini_gelpad_{side}",
                mesh_cfg=gel_mesh_cfg,
                constitution_cfg=UipcDeformableObjectCfg.StableNeoHookeanCfg(
                    youngs_modulus=args_cli.gel_youngs_modulus
                ),
            )
            if mode in ("none", "soft"):
                cfg = cfg.replace(
                    constraint_cfg=UipcIsaacAttachmentsCfg(
                        # much softer attachments give way under the grip force, the gelpads then press too weakly.
                        # Given per mass, so that it is independent of the time step (ratio 3000 at dt = 0.005).
                        constraint_stiffness_per_mass=1.2e8,
                        body_name=f"gelsight_mini_case_{side}",
                        isaaclab_rigid_body_prim_path=path,
                    )
                )
            self.gels[side] = UipcDeformableObject(cfg)

        color = (0.9, 0.75, 0.2) if args_cli.object == "rigid" else (0.8, 0.5, 0.8)
        spawn = sim_utils.MeshCuboidCfg(
            size=(CUBE_SIZE,) * 3, visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=color)
        )
        init = AssetBaseCfg.InitialStateCfg(pos=(CUBE_CENTER[0], y, CUBE_CENTER[2]))
        mesh_cfg = TetMeshCfg(stop_quality=8, max_its=100, edge_length_r=1 / 10)
        if args_cli.object == "rigid":
            self.cube = UipcRigidObject(
                UipcRigidObjectCfg(
                    prim_path=f"/World/Cube_{mode}",
                    spawn=spawn,
                    init_state=init,
                    mesh_cfg=mesh_cfg,
                    constitution_cfg=UipcRigidObjectCfg.AffineBodyConstitutionCfg(),
                )
            )
        else:
            self.cube = UipcDeformableObject(
                UipcDeformableObjectCfg(
                    prim_path=f"/World/Cube_{mode}",
                    spawn=spawn,
                    init_state=init,
                    mesh_cfg=mesh_cfg,
                    constitution_cfg=UipcDeformableObjectCfg.StableNeoHookeanCfg(
                        youngs_modulus=args_cli.soft_youngs_modulus
                    ),
                )
            )
        self.attachments = []
        self.coupling = None

    def create_attachments(self):
        """Call after all UIPC objects of all cells are created (requirement of the carrier)."""
        for side, gel in self.gels.items():
            if self.mode == "uipc":
                self.robot.attach(gel, f"gelsight_mini_case_{side}")
            elif self.mode == "carrier":
                cfg = UipcIsaacCarrierAttachmentsCfg(
                    isaaclab_rigid_body_prim_path=f"/World/Robot_{self.mode}",
                    body_name=f"gelsight_mini_case_{side}",
                    debug_vis=not args_cli.headless,
                )
                self.attachments.append(UipcIsaacCarrierAttachments(cfg, gel, self.robot))
            else:
                gel.constraint.isaaclab_rigid_object = self.robot
                self.attachments.append(gel.constraint)

    def start(self):
        """Call after ``sim.reset()``."""
        self.arm_ids = self.robot.find_joints("panda_joint[1-7]")[0]
        self.finger_ids = self.robot.find_joints("panda_finger_joint.*")[0]
        self.tcp_id = self.robot.find_bodies("TCP")[0][0]
        self.joint_pos = self.robot.data.default_joint_pos.clone()
        self.q_start = self.joint_pos[:, self.arm_ids].clone()
        # start in the zero arm configuration (the USD pose of the gelpads)
        self.joint_pos[:, self.arm_ids] = 0.0
        self.robot.write_joint_state_to_sim(self.joint_pos, torch.zeros_like(self.joint_pos))

    def settle(self, k: int):
        """Moves smoothly (kinematically) to the start pose, the gelpads follow."""
        a = min(1.0, (k + 1) * DT / SETTLE_MOVE_DURATION)
        self.joint_pos[:, self.arm_ids] = self.q_start * (0.5 - 0.5 * np.cos(np.pi * a))
        self.joint_pos[:, self.finger_ids] = FINGER_OPEN
        self.robot.write_joint_state_to_sim(self.joint_pos, torch.zeros_like(self.joint_pos))
        self.robot.set_joint_position_target(self.joint_pos)
        self.robot.write_data_to_sim()

    def start_motion(self):
        """Call at the end of settling: remembers the TCP pose and enables the coupling."""
        self.tcp_pos = self.robot.data.body_pos_w[:, self.tcp_id].clone()
        self.tcp_quat = self.robot.data.body_quat_w[:, self.tcp_id].clone()
        self.default_cube_pose = (
            self.cube.data.root_pose_w.clone()
            if args_cli.object == "rigid"
            else self.cube.default_nodal_state_w[..., :3].clone()
        )
        if self.mode in ("soft", "carrier"):
            self.coupling = UipcIsaacCoupling(
                self.cube.uipc_sim, self.attachments, UipcIsaacCouplingCfg(smoothing=args_cli.smoothing)
            )

    def move(self, dz: float, finger_target: float):
        root = self.robot.data.root_pose_w
        offset = torch.tensor([[0.0, 0.0, dz]], device=self.tcp_pos.device)
        target = math_utils.subtract_frame_transforms(root[:, :3], root[:, 3:7], self.tcp_pos + offset, self.tcp_quat)
        self.robot.set_ee_pose_target(*target)  # arm joint targets via IK in write_data_to_sim()
        fingers = torch.full((1, len(self.finger_ids)), finger_target, device=self.tcp_pos.device)
        self.robot.set_joint_position_target(fingers, joint_ids=self.finger_ids)
        self.robot.write_data_to_sim()

    def reset_cube(self):
        """Puts the cube back, while the gripper is open and above it."""
        if args_cli.object == "rigid":
            self.cube.write_root_pose_to_sim(self.default_cube_pose)
            self.cube.write_root_velocity_to_sim(torch.zeros((1, 6)))
        else:
            self.cube.write_nodal_pos_to_sim(self.default_cube_pose)
            self.cube.write_nodal_velocity_to_sim(torch.zeros_like(self.default_cube_pose))

    def readout(self) -> dict:
        """Finger gap [mm] and mean force of the two gelpads on their case [N]; lift height of the cube [mm]."""
        if self.mode == "uipc":
            # mean over both fingers: cancels the sway of the fingers (both move in the same direction)
            forces = np.array([[self.robot.compute_drive_forces()[self.finger_ids].mean()]])
        elif self.coupling is not None:
            forces = self.coupling.wrenches[:, :3]
        else:
            forces = np.stack([attachment.compute_reaction_wrench()[0] for attachment in self.attachments])
        if args_cli.object == "rigid":
            cube_z = self.cube.data.root_pos_w[0, 2].item()
        else:
            cube_z = float(self.cube._sim_nodal_positions_w()[:, 2].mean())
        return {
            "finger_gap_mm": 2000.0 * self.robot.data.joint_pos[0, self.finger_ids].mean().item(),
            "force_N": float(np.linalg.norm(forces, axis=1).mean()),
            "cube_height_mm": 1000.0 * (cube_z - CUBE_CENTER[2]),
        }


class ReadoutWindow:
    """Small window with the values of all cells."""

    def __init__(self, cells: list[Cell]):
        import omni.ui as ui

        self.window = ui.Window("UIPC coupling comparison", width=520, height=60 + 30 * len(cells))
        self.labels = {}
        with self.window.frame:
            with ui.VStack(spacing=4):
                self.phase = ui.Label("", height=24)
                for cell in cells:
                    r, g, b = COLORS[cell.mode]
                    color = 0xFF000000 | (int(b * 255) << 16) | (int(g * 255) << 8) | int(r * 255)  # ABGR
                    self.labels[cell.mode] = ui.Label("", height=24, style={"color": color, "font_size": 16})

    def update(self, phase: str, values: dict[str, dict]):
        self.phase.text = f"phase: {phase}"
        for mode, v in values.items():
            applied = {"uipc": "finger drive", "none": "measured only"}.get(mode, "applied")
            self.labels[
                mode
            ].text = f"{LABELS[mode]}: gap {v['finger_gap_mm']:.1f} mm | force {v['force_N']:.2f} N ({applied})"


def setup_visuals(cells: list[Cell]):
    sim_utils.GroundPlaneCfg().func("/World/defaultGroundPlane", sim_utils.GroundPlaneCfg())
    for cell in cells:
        # table up to the UIPC ground (on which the cube rests) and a colored marker in front of it
        table = sim_utils.MeshCuboidCfg(
            size=(0.2, 0.3, GROUND_Z),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=COLORS[cell.mode], roughness=0.8),
        )
        table.func(f"/World/Table_{cell.mode}", table, translation=(CUBE_CENTER[0], cell.y, GROUND_Z / 2))

    dome = sim_utils.DomeLightCfg(intensity=400.0, color=(0.75, 0.75, 0.75))
    dome.func("/World/DomeLight", dome)
    sun = sim_utils.DistantLightCfg(intensity=900.0, color=(1.0, 0.97, 0.9), angle=1.0)
    sun.func("/World/SunLight", sun, orientation=(0.88, 0.25, 0.35, 0.2))


def main():
    # external forces in every solver iteration: needed for correct coupling forces, see `UipcIsaacCoupling`
    physx_cfg = sim_utils.PhysxCfg(enable_external_forces_every_iteration=True)
    sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=DT, device="cuda", physx=physx_cfg))
    uipc_sim = UipcSim(
        UipcSimCfg(dt=DT, ground_height=GROUND_Z, contact=UipcSimCfg.Contact(d_hat=1e-4, default_friction_ratio=0.95))
    )
    modes = [mode for mode in MODES if mode in args_cli.modes]
    cells = [Cell(mode, SPACING * i, uipc_sim) for i, mode in enumerate(modes)]
    for cell in cells:
        cell.create_attachments()
    setup_visuals(cells)
    uipc_sim.setup_sim()
    sim.reset()
    center = SPACING * (len(cells) - 1) / 2
    sim.set_camera_view(eye=(0.9 + 0.4 * len(cells), center, 1.2), target=(0.45, center, 0.3))
    for cell in cells:
        cell.start()
    window = None if args_cli.headless else ReadoutWindow(cells)

    def step():
        sim.step(render=True)
        for cell in cells:
            cell.robot.update(DT)
            cell.cube.update(DT)

    print("[INFO]: Moving to the start pose...", flush=True)
    for k in range(round(SETTLE_DURATION / DT)):
        for cell in cells:
            cell.settle(k)
        step()
    for cell in cells:
        cell.start_motion()

    rows = []
    for cycle in itertools.count():
        if (args_cli.cycles and cycle >= args_cli.cycles) or not simulation_app.is_running():
            break
        height, closed = 0.0, 0.0  # TCP offset and how far the fingers are closed (0..1)
        for phase, duration, end_height, end_closed in CYCLE:
            num_steps = round(duration / DT)
            start_height, start_closed = height, closed
            for k in range(num_steps):
                if not simulation_app.is_running():
                    return
                a = (k + 1) / num_steps
                height = start_height + (end_height - start_height) * a
                closed = start_closed + (float(end_closed) - start_closed) * a
                for cell in cells:
                    cell.move(height, FINGER_OPEN + (args_cli.finger_target - FINGER_OPEN) * closed)
                step()
                values = {cell.mode: cell.readout() for cell in cells}
                rows += [{"cycle": cycle, "phase": phase, "step": k, "mode": m, **v} for m, v in values.items()]
                if window is not None:
                    window.update(phase, values)
            summary = " | ".join(
                f"{m}: gap {v['finger_gap_mm']:.1f} mm, force {v['force_N']:.2f} N, cube {v['cube_height_mm']:.0f} mm"
                for m, v in values.items()
            )
            print(f"[cycle {cycle}] end of {phase:8s} | {summary}", flush=True)
        for cell in cells:
            cell.reset_cube()
        if args_cli.csv and rows:
            with open(args_cli.csv, "w", newline="") as file:
                writer = csv.DictWriter(file, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
    print("[INFO]: Done.", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as err:
        carb.log_error(err)
        carb.log_error(traceback.format_exc())
        raise
    finally:
        simulation.close()
