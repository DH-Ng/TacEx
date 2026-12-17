"""Finds the PhysX ``compliantContactStiffness`` of the GelSight Mini gelpad for a measured gel stiffness.

The value is not the stiffness of the gel: the result also depends on the contacts PhysX generates. This script puts a
flat cylindrical indenter with a given weight on the gel, measures how deep it sinks and scales the value until the
simulated stiffness matches ``--stiffness`` (from ``press_test_franka.py``). Use the same indenter radius as on the real
robot and the time step of your task.

    python scripts/sensor_calibration/fit_gel_stiffness_sim.py --stiffness 3.0 --indenter_radius 5
"""

import argparse
import contextlib
import os
import sys

from isaaclab.app import launch_simulation

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--stiffness", type=float, required=True, help="Measured gel stiffness in N/mm.")
parser.add_argument("--indenter_radius", type=float, default=5.0, help="In mm.")
parser.add_argument("--depth", type=float, default=1.0, help="Depth at which the stiffness is matched, in mm.")
parser.add_argument("--dt", type=float, default=1 / 120, help="Physics time step of your task.")
parser.add_argument("--iterations", type=int, default=4)
args = parser.parse_args()
simulation = contextlib.ExitStack()
simulation.enter_context(launch_simulation(None, {"viz": "none"}))
import omni.kit.app

app = omni.kit.app.get_app()

"""Rest everything follows."""

import torch

from pxr import Sdf, UsdPhysics

import isaaclab.sim as sim_utils
from isaaclab.assets import RigidObject, RigidObjectCfg

from tacex_assets import TACEX_ASSETS_DATA_DIR

SENSOR_USD = f"{TACEX_ASSETS_DATA_DIR}/Sensors/GelSight_Mini/GelSight_Mini.usd"
SURFACE, HEIGHT, Z = 0.028, 0.004, 0.5


def measure_depth(contact_stiffness: float, mass: float) -> float:
    """Depth (mm) at which a weight of ``mass`` kg comes to rest on the gel."""
    sim_utils.create_new_stage()
    sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=args.dt))
    asset = sim_utils.UsdFileCfg(usd_path=SENSOR_USD)
    asset.func("/World/Sensor", asset, translation=(0.0, 0.0, Z))
    stage = sim_utils.get_current_stage()
    stage.GetPrimAtPath("/World/Sensor/Gelpad").GetVariantSet("physics").SetVariantSelection("physx_rigid")
    for path in ("/World/Sensor/Case", "/World/Sensor/Gelpad"):
        UsdPhysics.RigidBodyAPI(stage.GetPrimAtPath(path)).CreateKinematicEnabledAttr(True)
        stage.GetPrimAtPath(path).GetAttribute("physxRigidBody:enableCCD").Set(False)
    # only the gel: without the plate and case colliders nothing else can carry the weight
    for path in ("/World/Sensor/Case/plate/mesh", "/World/Sensor/Case/case/mesh"):
        UsdPhysics.CollisionAPI(stage.GetPrimAtPath(path)).CreateCollisionEnabledAttr(False)
    material = stage.GetPrimAtPath("/World/Sensor/Gelpad/gelpad_material")
    material.CreateAttribute("physxMaterial:compliantContactStiffness", Sdf.ValueTypeNames.Float).Set(contact_stiffness)
    # strong damping, only to let the weight come to rest quickly
    material.CreateAttribute("physxMaterial:compliantContactDamping", Sdf.ValueTypeNames.Float).Set(
        float((contact_stiffness * mass) ** 0.5)
    )
    height = 0.006
    indenter = RigidObject(
        RigidObjectCfg(
            prim_path="/World/indenter",
            spawn=sim_utils.CylinderCfg(
                radius=args.indenter_radius / 1000,
                height=height,
                rigid_props=sim_utils.RigidBodyPropertiesCfg(),
                mass_props=sim_utils.MassPropertiesCfg(mass=mass),
                collision_props=sim_utils.CollisionPropertiesCfg(contact_offset=0.001, rest_offset=0.0),
            ),
            init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, Z + SURFACE + height / 2 + 0.0001)),
        )
    )
    sim.reset()
    for _ in range(int(3.0 / args.dt)):
        sim.step(render=False)
    indenter.update(args.dt)
    face = float(indenter.data.root_pos_w.torch[0, 2]) - height / 2 - Z
    tilt = float(torch.linalg.vector_norm(indenter.data.root_quat_w.torch[0, :2]))
    sim.clear_instance()
    if tilt > 0.02:
        print("[WARNING] The indenter tipped over, the result is not reliable.")
    return (SURFACE - face) * 1000


def main():
    force = args.stiffness * args.depth  # N
    mass = force / 9.81
    value = args.stiffness * 1000 / 4  # start: four contact points
    for i in range(args.iterations):
        depth = measure_depth(value, mass)
        if not 0.0 < depth < HEIGHT * 1000:
            raise RuntimeError(f"The indenter rests {depth:.2f} mm below the gel surface, outside the gel.")
        simulated = force / depth
        print(f"[{i}] compliantContactStiffness {value:9.1f} -> depth {depth:.3f} mm, {simulated:.2f} N/mm")
        if abs(depth - args.depth) < 0.02 * args.depth:
            break
        value *= args.stiffness / simulated
    else:
        print("[WARNING] Not converged.")
        return
    print(f"RESULT compliantContactStiffness = {value:.1f} for {args.stiffness} N/mm")


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    os._exit(0)  # Kit hangs on simulation.close() after several stages
