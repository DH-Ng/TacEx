"""Checks that the gelpad meshes of the robot assets are where the sensor configs expect the gel surface.

The contact depth of the sensor is measured from ``gelpad_underside_to_camera_distance_m + gelpad height`` in front of
the camera, which sits at the origin of the sensor case. The asset is not read for this, so a gelpad mesh placed
elsewhere goes unnoticed in the simulation.

Run:  python -m pytest source/tacex_assets/test/test_gelsight_geometry.py -v
"""

import contextlib

from isaaclab.app import launch_simulation

simulation = contextlib.ExitStack()
simulation.enter_context(launch_simulation(None, {"headless": True, "enable_cameras": True}))

"""Rest everything follows."""

import pytest
from pxr import Gf, Usd, UsdGeom, UsdShade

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


def _single(usd: str):
    root = "/panda_arm_single_adapter"
    return pytest.param(f"{_SINGLE}/{usd}.usd", f"{root}/gelsight_mini_case", f"{root}/gelsight_mini_gelpad/mesh")


# add new robot assets with GelSight Mini sensors here: (usd file, sensor case prim, gelpad mesh prim)
ASSETS = [
    _gripper("physx_rigid_gelpads_flattened", "left"),
    _gripper("physx_rigid_gelpads_flattened", "right"),
    _gripper("uipc_gelpads", "left"),
    _gripper("uipc_gelpads", "right"),
    _single("physx_rigid_gelpad"),
    _single("uipc_gelpad"),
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


@pytest.mark.parametrize("usd, case_path, mesh_path", ASSETS)
def test_plate_limits_the_indentation(usd, case_path, mesh_path):
    """A grasped object is stopped by the plate collider (its front + rest offset) at ``max_indentation_depth``."""
    stage = Usd.Stage.Open(f"{TACEX_ASSETS_DATA_DIR}/{usd}")
    case = stage.GetPrimAtPath(case_path)
    cache = UsdGeom.XformCache()

    def stop(name: str) -> float:
        mesh = stage.GetPrimAtPath(f"{case_path}/{name}/mesh")
        mesh_to_case = cache.GetLocalToWorldTransform(mesh) * cache.GetLocalToWorldTransform(case).GetInverse()
        front = max(mesh_to_case.Transform(Gf.Vec3d(p))[2] for p in UsdGeom.Mesh(mesh).GetPointsAttr().Get())
        return front * UsdGeom.GetStageMetersPerUnit(stage) + mesh.GetAttribute("physxCollision:restOffset").Get()

    cfg = GELSIGHT_MINI_TAXIM_CFG
    depth = cfg.get_gel_surface_to_camera_distance_m() - stop("plate")
    assert depth == pytest.approx(cfg.max_indentation_depth, abs=TOLERANCE_M)
    assert stop("case") < stop("plate"), "the case would stop the object before the plate does"


@pytest.mark.parametrize("usd, case_path, mesh_path", ASSETS)
def test_gelpad_mesh_is_welded(usd, case_path, mesh_path):
    stage = Usd.Stage.Open(f"{TACEX_ASSETS_DATA_DIR}/{usd}")
    mesh = UsdGeom.Mesh(stage.GetPrimAtPath(mesh_path))
    points = [tuple(p) for p in mesh.GetPointsAttr().Get()]
    assert len(points) == len(set(points)), "gelpad mesh has duplicated vertices"


@pytest.mark.parametrize("usd, case_path, mesh_path", ASSETS)
def test_sensor_meshes_are_hidden_from_the_sensor_camera(usd, case_path, mesh_path):
    """The camera sits behind the gel and plate: without these primvars they show up in its depth image."""
    stage = Usd.Stage.Open(f"{TACEX_ASSETS_DATA_DIR}/{usd}")
    for path in (mesh_path, f"{case_path}/plate/mesh", f"{case_path}/case/mesh"):
        for name in ("doNotCastShadows", "invisibleToSecondaryRays"):
            assert stage.GetPrimAtPath(path).GetAttribute(f"primvars:{name}").Get() is True, f"{path}: {name}"


@pytest.mark.parametrize("usd, case_path, mesh_path", ASSETS)
def test_gelpad_is_not_seen_by_the_sensor(usd, case_path, mesh_path):
    """Isaac Lab 3.0 renders the gel despite the primvars, the sensor would read a full indentation.

    The pad therefore has to be hidden by default, or have a cut-out (fully transparent) material.
    """
    stage = Usd.Stage.Open(f"{TACEX_ASSETS_DATA_DIR}/{usd}")
    mesh = stage.GetPrimAtPath(mesh_path)
    if UsdGeom.Imageable(mesh).ComputeVisibility() == UsdGeom.Tokens.invisible:
        return
    material = UsdShade.MaterialBindingAPI(mesh).ComputeBoundMaterial()[0]
    shader = UsdShade.Shader(material.GetPrim().GetChildren()[0])
    assert shader.GetInput("enable_opacity") and shader.GetInput("enable_opacity").Get() is True
    assert shader.GetInput("opacity_constant").Get() < shader.GetInput("opacity_threshold").Get()
