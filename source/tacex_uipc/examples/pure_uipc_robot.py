"""Pure UIPC robot: a Franka with two GelSight Mini gelpads grips and lifts a cube, simulated entirely in UIPC.

The robot (``UipcRobot``), its joint drives, the gelpads and the cube are simulated by libuipc, Isaac Sim only renders
them. PhysX does not simulate anything here. The motion loops: approach, close, lift, hold, lower, open, retract.

Usage (Isaac Lab python):
    python source/tacex_uipc/examples/pure_uipc_robot.py
    python source/tacex_uipc/examples/pure_uipc_robot.py --object soft
    python source/tacex_uipc/examples/pure_uipc_robot.py --headless --cycles 1

Note: the joint drives of the ``UipcRobot`` have no force limit. Closing the fingers much further than the default
crushes the cube and can crash the solver.
"""

from __future__ import annotations

import argparse
import contextlib

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--object", default="rigid", choices=["rigid", "soft"], help="UIPC cube: affine or FEM body.")
parser.add_argument("--soft_youngs_modulus", type=float, default=0.05, help="Soft cube Young's modulus [MPa].")
parser.add_argument(
    "--finger_target",
    type=float,
    default=None,
    help="Joint position of the closed fingers [m], contact with the cube is at about 0.0147. Default: 0.0139 for the"
    " rigid cube, 0.013 for the soft cube (it slips out of a lighter grip).",
)
parser.add_argument("--cycles", type=int, default=0, help="Number of motion cycles, 0 = until the window is closed.")
add_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.enable_cameras = True  # loads omni.ui (tacex_uipc)
if args_cli.finger_target is None:
    args_cli.finger_target = 0.0139 if args_cli.object == "rigid" else 0.013

simulation = contextlib.ExitStack()
simulation.enter_context(launch_simulation(None, args_cli))
import omni.kit.app

simulation_app = omni.kit.app.get_app()

import itertools
import torch
import traceback

import carb

import isaaclab.sim as sim_utils
import isaaclab.utils.math as math_utils
from isaaclab.assets import AssetBaseCfg

from tacex_assets.robots.franka.franka_gsmini_gripper_uipc import FRANKA_PANDA_ARM_GSMINI_GRIPPER_HIGH_PD_UIPC_CFG
from tacex_uipc import UipcSim, UipcSimCfg
from tacex_uipc.objects import (
    UipcDeformableObject,
    UipcDeformableObjectCfg,
    UipcRigidObject,
    UipcRigidObjectCfg,
)
from tacex_uipc.objects.robot import UipcRobot, UipcRobotCfg
from tacex_uipc.utils import TetMeshCfg

DT = 0.01
CUBE_SIZE = 0.03
APPROACH_HEIGHT = 0.05
LIFT_HEIGHT = 0.05
CUBE_CENTER = (0.4878, 0.0, 0.3035)
TABLE_TOP = CUBE_CENTER[2] - CUBE_SIZE / 2 - 5e-4  # gaps: UIPC rejects initial contact
TABLE_SIZE = (0.2, 0.3, TABLE_TOP - 1e-3)
# the cube is gripped above its center, so that the lowest part of the right finger stays above the table
GRASP_HEIGHT = -APPROACH_HEIGHT + 0.012
FINGER_OPEN = 0.04
# (phase, steps, TCP height at the end relative to the start, fingers closed at the end)
CYCLE = [
    ("approach", 50, GRASP_HEIGHT, False),
    ("close", 60, GRASP_HEIGHT, True),
    ("lift", 60, GRASP_HEIGHT + LIFT_HEIGHT, True),
    ("hold", 60, GRASP_HEIGHT + LIFT_HEIGHT, True),
    ("lower", 60, GRASP_HEIGHT, True),
    ("open", 50, GRASP_HEIGHT, False),
    ("retract", 50, 0.0, False),
]


def design_scene(uipc_sim: UipcSim):
    """Creates the robot, its gelpads, the cube and the visuals."""
    asset = FRANKA_PANDA_ARM_GSMINI_GRIPPER_HIGH_PD_UIPC_CFG
    # -- the robot: same USD as the Isaac robot, but simulated by UIPC
    robot = UipcRobot(
        UipcRobotCfg(
            prim_path="/World/Robot",
            usd_path=asset.spawn.usd_path,
            init_joint_pos=asset.init_state.joint_pos,
            max_joint_velocity={"panda_joint.*": 2.5, "panda_finger.*": 0.2},
            ik_body_name="TCP",
            ik_joint_names=["panda_joint[1-7]"],
        ),
        uipc_sim,
    )

    # -- gelpads, stitched to the sensor cases of the robot
    gels = []
    for side in ("left", "right"):
        gel = UipcDeformableObject(
            UipcDeformableObjectCfg(
                prim_path=f"/World/Robot/gsmini_gelpad_{side}",
                mesh_cfg=TetMeshCfg(stop_quality=8, max_its=100, edge_length_r=1 / 20),
                constitution_cfg=UipcDeformableObjectCfg.StableNeoHookeanCfg(),
            )
        )
        robot.attach(gel, f"gelsight_mini_case_{side}")
        gels.append(gel)

    # -- table: fixed affine body. It gets its own contact element, since the robot links ignore the default element
    # (which the ground, the cube and the gelpads use) but collide with all others.
    table = UipcRigidObject(
        UipcRigidObjectCfg(
            prim_path="/World/Table",
            spawn=sim_utils.MeshCuboidCfg(
                size=TABLE_SIZE,
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.35, 0.3, 0.25), roughness=0.8),
            ),
            init_state=AssetBaseCfg.InitialStateCfg(pos=(CUBE_CENTER[0], 0.0, TABLE_TOP - TABLE_SIZE[2] / 2)),
            mesh_cfg=TetMeshCfg(stop_quality=8, max_its=100, edge_length_r=1 / 5),
            constitution_cfg=UipcRigidObjectCfg.AffineBodyConstitutionCfg(kinematic=True),
        )
    )
    uipc_sim.scene.contact_tabular().create("table").apply_to(table.geo_slot_list[0].geometry())

    # -- cube, resting on the table
    color = (0.9, 0.75, 0.2) if args_cli.object == "rigid" else (0.8, 0.5, 0.8)
    spawn = sim_utils.MeshCuboidCfg(
        size=(CUBE_SIZE,) * 3, visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=color)
    )
    init = AssetBaseCfg.InitialStateCfg(pos=CUBE_CENTER)
    mesh_cfg = TetMeshCfg(stop_quality=8, max_its=100, edge_length_r=1 / 10)
    if args_cli.object == "rigid":
        cube = UipcRigidObject(
            UipcRigidObjectCfg(
                prim_path="/World/Cube",
                spawn=spawn,
                init_state=init,
                mesh_cfg=mesh_cfg,
                constitution_cfg=UipcRigidObjectCfg.AffineBodyConstitutionCfg(),
            )
        )
    else:
        cube = UipcDeformableObject(
            UipcDeformableObjectCfg(
                prim_path="/World/Cube",
                spawn=spawn,
                init_state=init,
                mesh_cfg=mesh_cfg,
                constitution_cfg=UipcDeformableObjectCfg.StableNeoHookeanCfg(
                    youngs_modulus=args_cli.soft_youngs_modulus
                ),
            )
        )

    # -- visuals only: floor, lights
    sim_utils.GroundPlaneCfg().func("/World/defaultGroundPlane", sim_utils.GroundPlaneCfg())
    dome = sim_utils.DomeLightCfg(intensity=400.0, color=(0.75, 0.75, 0.75))
    dome.func("/World/DomeLight", dome)
    sun = sim_utils.DistantLightCfg(intensity=900.0, color=(1.0, 0.97, 0.9), angle=1.0)
    sun.func("/World/SunLight", sun, orientation=(0.88, 0.25, 0.35, 0.2))
    return robot, gels, cube


def run_simulator(sim: sim_utils.SimulationContext, robot: UipcRobot, cube):
    finger_ids = robot.find_joints("panda_finger_joint.*")[0]
    tcp_id = robot.find_bodies("TCP")[0][0]

    # teleport robot and gelpads from the USD pose to the start pose
    joint_pos = robot.data.default_joint_pos.clone()
    joint_pos[:, finger_ids] = FINGER_OPEN
    robot.write_joint_state_to_sim(joint_pos, torch.zeros_like(joint_pos))
    robot.set_joint_position_target(joint_pos)

    tcp_pos = robot.data.body_pos_w[:, tcp_id].clone()
    tcp_quat = robot.data.body_quat_w[:, tcp_id].clone()
    if args_cli.object == "rigid":
        cube_default = cube.data.root_pose_w.clone()
    else:
        cube_default = cube.default_nodal_state_w[..., :3].clone()

    for cycle in itertools.count():
        if args_cli.cycles and cycle >= args_cli.cycles:
            break
        height, closed = 0.0, 0.0  # TCP offset and how far the fingers are closed (0..1)
        for phase, num_steps, end_height, end_closed in CYCLE:
            start_height, start_closed = height, closed
            for k in range(num_steps):
                if not simulation_app.is_running():
                    return
                a = (k + 1) / num_steps
                height = start_height + (end_height - start_height) * a
                closed = start_closed + (float(end_closed) - start_closed) * a

                # arm: Cartesian target of the TCP (robot base frame), fingers: joint position target
                target_w = tcp_pos + torch.tensor([[0.0, 0.0, height]], device=tcp_pos.device)
                root = robot.data.root_pose_w
                target_b = math_utils.subtract_frame_transforms(root[:, :3], root[:, 3:], target_w, tcp_quat)
                robot.set_ee_pose_target(*target_b)
                finger = FINGER_OPEN + (args_cli.finger_target - FINGER_OPEN) * closed
                robot.set_joint_position_target(
                    torch.full((1, len(finger_ids)), finger, device=tcp_pos.device), joint_ids=finger_ids
                )
                robot.write_data_to_sim()

                sim.step()  # steps UIPC (physics callback) and renders

                robot.update(DT)
                cube.update(DT)
            cube_z = (
                cube.data.root_pos_w[0, 2].item()
                if args_cli.object == "rigid"
                else float(cube._sim_nodal_positions_w()[:, 2].mean())
            )
            print(
                f"[cycle {cycle}] end of {phase:8s} | finger gap"
                f" {2000 * robot.data.joint_pos[0, finger_ids].mean().item():.1f} mm | TCP error"
                f" {1000 * (robot.data.body_pos_w[0, tcp_id] - target_w[0]).norm().item():.2f} mm | cube height"
                f" {1000 * (cube_z - CUBE_CENTER[2]):.0f} mm",
                flush=True,
            )
        # put the cube back, while the gripper is open and above it
        if args_cli.object == "rigid":
            cube.write_root_pose_to_sim(cube_default)
            cube.write_root_velocity_to_sim(torch.zeros((1, 6)))
        else:
            cube.write_nodal_pos_to_sim(cube_default)
            cube.write_nodal_velocity_to_sim(torch.zeros_like(cube_default))
    print("[INFO]: Done.", flush=True)


def main():
    sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=DT, device="cuda"))
    uipc_sim = UipcSim(
        UipcSimCfg(dt=DT, ground_height=0.0, contact=UipcSimCfg.Contact(d_hat=1e-4, default_friction_ratio=0.95))
    )
    robot, _, cube = design_scene(uipc_sim)
    # the robot, its joints and the gelpad attachments are added to the UIPC world here
    uipc_sim.setup_sim()
    sim.reset()
    sim.set_camera_view(eye=(1.25, -0.75, 0.75), target=(0.3, 0.0, 0.4))
    print("[INFO]: Setup complete...", flush=True)
    run_simulator(sim, robot, cube)


if __name__ == "__main__":
    try:
        main()
    except Exception as err:
        carb.log_error(err)
        carb.log_error(traceback.format_exc())
        raise
    finally:
        simulation.close()
