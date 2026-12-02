"""Checks that the gelpad meshes of the robot assets are where the sensor configs expect the gel surface.

The contact depth of the sensor is measured from ``gelpad_underside_to_camera_distance_m + gelpad height`` in front of
the camera, which sits at the origin of the sensor case. The asset is not read for this, so a gelpad mesh placed
elsewhere goes unnoticed in the simulation.

Run:  python -m pytest source/tacex_assets/test/test_gelsight_geometry.py -v
"""

from isaaclab.app import AppLauncher

app_launcher = AppLauncher(headless=True, enable_cameras=True)
simulation_app = app_launcher.app

"""Rest everything follows."""

import pytest
from pxr import Gf, Usd, UsdGeom

from tacex_assets import TACEX_ASSETS_DATA_DIR
from tacex_assets.sensors.gelsight_mini import GELSIGHT_MINI_TAXIM_CFG

TOLERANCE_M = 0.05e-3

_GRIPPER = "Robots/Franka/GelSight_Mini/Gripper"
_SINGLE = "Robots/Franka/GelSight_Mini/Single_Adapter"


def _gripper(usd: str, side: str):
    root = "/panda"
    return pytest.param(
        f"{_GRIPPER}/{usd}.usd", f"{root}/gelsight_mini_case_{side}", f"{root}/gsmini_gelpad_{side}/mesh"
    )


def _single(usd: str, gelpad: str = "gelsight_mini_gelpad"):
    root = "/panda_arm_single_adapter"
    return pytest.param(f"{_SINGLE}/{usd}.usd", f"{root}/gelsight_mini_case", f"{root}/{gelpad}/mesh")


# add new robot assets with GelSight Mini sensors here: (usd file, sensor case prim, gelpad mesh prim)
ASSETS = [
    _gripper("physx_rigid_gelpads_flattened", "left"),
    _gripper("physx_rigid_gelpads_flattened", "right"),
    _gripper("uipc_gelpads", "left"),
    _gripper("uipc_gelpads", "right"),
    _single("physx_rigid_gelpad"),
    _single("physx_soft_gelpad"),
    _single("uipc_gelpad"),
    _single("uipc_textured_gelpad", "gelsight_mini_gelpad_textured"),
]


@pytest.mark.parametrize("usd, case_path, mesh_path", ASSETS)
def test_gel_surface_position(usd, case_path, mesh_path):
    stage = Usd.Stage.Open(f"{TACEX_ASSETS_DATA_DIR}/{usd}")
    case, mesh = stage.GetPrimAtPath(case_path), stage.GetPrimAtPath(mesh_path)
    assert case and mesh, "prim not found"
    cache = UsdGeom.XformCache()
    mesh_to_case = cache.GetLocalToWorldTransform(mesh) * cache.GetLocalToWorldTransform(case).GetInverse()
    points = UsdGeom.Mesh(mesh).GetPointsAttr().Get()
    # the camera looks along +z of the case: the gel surface is the farthest point
    surface = max(mesh_to_case.Transform(Gf.Vec3d(p))[2] for p in points) * UsdGeom.GetStageMetersPerUnit(stage)
    expected = GELSIGHT_MINI_TAXIM_CFG.get_gel_surface_to_camera_distance_m()
    assert surface == pytest.approx(expected, abs=TOLERANCE_M), (
        f"gel surface of {mesh_path} is {1000 * surface:.3f} mm in front of the camera, "
        f"the sensor expects {1000 * expected:.3f} mm"
    )
