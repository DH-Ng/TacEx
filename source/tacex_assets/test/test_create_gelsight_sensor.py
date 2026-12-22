"""Checks ``scripts/tools/assets/create_gelsight_sensor.py`` with simple box meshes. Does not need Isaac Sim.

Run:  python -m pytest source/tacex_assets/test/test_create_gelsight_sensor.py -v
"""

import importlib.util
import trimesh
from pathlib import Path

import pytest
from pxr import Usd, UsdGeom, UsdPhysics

_SCRIPT = Path(__file__).resolve().parents[3] / "scripts" / "tools" / "assets" / "create_gelsight_sensor.py"
_spec = importlib.util.spec_from_file_location("create_gelsight_sensor", _SCRIPT)
tool = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(tool)


def _box(z_min: float, z_max: float) -> trimesh.Trimesh:
    box = trimesh.creation.box(extents=(0.02, 0.016, z_max - z_min))
    box.apply_translation((0.0, 0.0, (z_min + z_max) / 2))
    return box


def test_sensor_usd(tmp_path):
    output = tmp_path / "Sensor.usd"
    dims = tool.create_sensor_usd(output, _box(0.0, 0.024), _box(0.024, 0.028), max_indentation_depth=0.0025)
    assert dims["surface_distance"] == pytest.approx(0.028)

    stage = Usd.Stage.Open(str(output))
    plate = stage.GetPrimAtPath("/Sensor/Case/plate/mesh")
    plate_front = max(p[2] for p in UsdGeom.Mesh(plate).GetPointsAttr().Get())
    assert 0.028 - (plate_front + plate.GetAttribute("physxCollision:restOffset").Get()) == pytest.approx(0.0025)

    for path in ("/Sensor/Gelpad/mesh", "/Sensor/Case/plate/mesh", "/Sensor/Case/case/mesh"):
        assert stage.GetPrimAtPath(path).GetAttribute("primvars:invisibleToSecondaryRays").Get() is True

    assert stage.GetPrimAtPath("/Sensor/Gelpad/Looks/Gel/Shader").GetAttribute("inputs:enable_opacity").Get() is True

    gelpad = stage.GetPrimAtPath("/Sensor/Gelpad")
    assert not gelpad.HasAPI(UsdPhysics.RigidBodyAPI)  # variant "none" by default
    gelpad.GetVariantSet("physics").SetVariantSelection("physx_rigid")
    assert gelpad.HasAPI(UsdPhysics.RigidBodyAPI)
    assert stage.GetPrimAtPath("/Sensor/Gelpad/mesh").HasAPI(UsdPhysics.CollisionAPI)

    cfg_path = tool.write_sensor_cfg(output, dims, 0.0025, (320, 240), 0.0634)
    compile(cfg_path.read_text(), str(cfg_path), "exec")


def test_case_in_front_of_the_plate_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="would stop objects before the plate"):
        tool.create_sensor_usd(tmp_path / "Sensor.usd", _box(0.0, 0.0255), _box(0.024, 0.028), 0.0025)
