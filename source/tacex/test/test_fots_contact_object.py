"""The FOTS twist and shear from the pose of the contact object, against what the sensor camera sees.

Run with the Isaac Lab python:  python -m pytest source/tacex/test/test_fots_contact_object.py -v
"""

import contextlib

from isaaclab.app import launch_simulation

simulation = contextlib.ExitStack()
simulation.enter_context(launch_simulation(None, {"headless": True, "enable_cameras": True}))

"""Rest everything follows."""

import math
import torch

import pytest

import isaaclab.sim as sim_utils
from isaaclab.assets import RigidObject, RigidObjectCfg
from isaaclab.utils.math import quat_apply

from tacex import GelSightSensor, GelSightSensorCfg

from tacex_assets.sensors.gelsight_mini.gsmini_taxim_fots import GELSIGHT_MINI_TAXIM_FOTS_CFG

ANGLE = math.radians(20.0)


def _contact_axis(sensor) -> float:
    """Direction of the long side of the contact in the image (rad, x right, y down)."""
    height = sensor.data.output["height_map"][0]
    y, x = torch.nonzero(height < 0.5 * height.min(), as_tuple=True)
    x, y = x.float() - x.float().mean(), y.float() - y.float().mean()
    return 0.5 * math.atan2(2 * (x * y).mean().item(), (x * x - y * y).mean().item())


def _scene(shear_source="contact_point", gel_deformation=True, deformation_res=None):
    sim_utils.SimulationContext.clear_instance()  # the scene of the previous test
    sim_utils.create_new_stage()
    sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=0.01, device="cuda"))
    cfg = GELSIGHT_MINI_TAXIM_FOTS_CFG.replace(
        prim_path="/World/env_0/Sensor",
        sensor_camera_cfg=GelSightSensorCfg.SensorCameraCfg(
            prim_name="Camera", update_period=0, resolution=(320, 240), data_types=["depth"],
            clipping_range_m=(0.024, 0.029),
        ),
        marker_motion_sim_cfg=GELSIGHT_MINI_TAXIM_FOTS_CFG.marker_motion_sim_cfg.replace(
            contact_object_prim_path_expr="/World/env_0/Object", shear_source=shear_source, gel_deformation=gel_deformation, deformation_res=deformation_res
        ),
        data_types=["tactile_rgb", "marker_motion", "height_map"],
        debug_vis=False,
        device="cuda",
    )  # fmt: skip
    gel = cfg.get_gel_surface_to_camera_distance_m()
    fixed = sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True)
    sim_utils.create_prim("/World/env_0", "Xform")
    body = sim_utils.create_prim("/World/env_0/Sensor", "Xform")
    sim_utils.define_rigid_body_properties(str(body.GetPath()), fixed)
    # a flat bar, pressed 1 mm into the gel
    bar = sim_utils.CuboidCfg(size=(0.008, 0.002, 0.004), rigid_props=fixed)
    bar.func("/World/env_0/Object", bar, translation=(0.0, 0.0, gel - 0.001 + 0.002))

    obj = RigidObject(RigidObjectCfg(prim_path="/World/env_0/Object", spawn=None))
    sensor = GelSightSensor(cfg)
    sim.reset()
    _step(sim, sensor)
    return sim, sensor, obj


def _step(sim, sensor):
    for _ in range(5):
        sim.step()
        sensor.update(0.01, force_recompute=True)


def _contact_centre(sensor) -> torch.Tensor:
    height = sensor.data.output["height_map"][0]
    return torch.nonzero(height < 0.5 * height.min()).float().mean(dim=0).flip(0)  # (x, y) px


def test_markers_turn_with_the_contact_object():
    sim, sensor, obj = _scene()
    before, axis_before = sensor.data.output["marker_motion"][0, 1].clone(), _contact_axis(sensor)

    pose = obj.data.root_pose_w.torch.clone()
    pose[:, 3:] = torch.tensor([0.0, 0.0, math.sin(ANGLE / 2), math.cos(ANGLE / 2)], device=pose.device)
    obj.write_root_pose_to_sim_index(root_pose=pose)
    _step(sim, sensor)

    markers = sensor.data.output["marker_motion"][0, 1]
    turned = _contact_axis(sensor) - axis_before
    assert turned == pytest.approx(math.copysign(ANGLE, turned), abs=math.radians(3)), "the camera sees the turn"

    # least squares rotation of the marker motion about the contact, in pixels
    centre = torch.tensor([160.0, 120.0], device=markers.device)
    offset, moved = before - centre, markers - before
    near = offset.norm(dim=1) < 50
    r, u = offset[near], moved[near]
    weight = torch.exp(-0.00038 * (r**2).sum(1))
    measured = ((r[:, 0] * u[:, 1] - r[:, 1] * u[:, 0]) * weight).sum() / ((r**2).sum(1) * weight**2).sum()
    assert math.asin(float(measured)) == pytest.approx(turned, abs=math.radians(3))


@pytest.mark.parametrize("slide", [(0.0005, 0.0), (0.0, 0.0005)])
@pytest.mark.parametrize("shear_source", ["contact_point", "object_origin"])
@pytest.mark.parametrize("gel_deformation, deformation_res", [(True, None), (True, (80, 60)), (False, None)])
def test_markers_slide_with_the_contact_object(slide, shear_source, gel_deformation, deformation_res):
    sim, sensor, obj = _scene(shear_source, gel_deformation, deformation_res)
    before, centre = sensor.data.output["marker_motion"][0, 1].clone(), _contact_centre(sensor)
    pose = obj.data.root_pose_w.torch.clone()
    pose[:, :2] += torch.tensor(slide, device=pose.device)
    obj.write_root_pose_to_sim_index(root_pose=pose)
    _step(sim, sensor)

    seen = _contact_centre(sensor) - centre  # px in the image
    assert seen.norm() > 5, "the camera sees the slide"
    moved = sensor.data.output["marker_motion"][0, 1] - before
    nearest = (before - centre).norm(dim=1).argmin()
    # same direction as in the image, and as far as shear_max and the decay allow
    assert torch.nn.functional.cosine_similarity(moved[nearest], seen, dim=0) > 0.95
    assert moved[nearest].norm() > 0.5 * min(seen.norm().item(), 10.0)


@pytest.mark.parametrize("shear_source", ["contact_point", "object_origin"])
def test_rolling(shear_source):
    """A turn about a line in the gel surface under the contact moves no point there, but the origin of the object."""
    sim, sensor, obj = _scene(shear_source)
    before = sensor.data.output["marker_motion"][0, 1].clone()
    surface = torch.tensor([0.0, 0.0, sensor.cfg.get_gel_surface_to_camera_distance_m()], device="cuda")
    angle = math.radians(5.0)
    turn = torch.tensor([0.0, math.sin(angle / 2), 0.0, math.cos(angle / 2)], device="cuda")
    pose = obj.data.root_pose_w.torch.clone()
    pose[:, :3] = surface + quat_apply(turn[None], pose[:, :3] - surface)
    pose[:, 3:] = turn
    obj.write_root_pose_to_sim_index(root_pose=pose)
    _step(sim, sensor)

    moved = (sensor.data.output["marker_motion"][0, 1] - before).norm(dim=1).max()
    # the origin is 1 mm above the surface, so it moves by about 0.09 mm = 1.4 px
    assert moved < 0.5 if shear_source == "contact_point" else moved > 1.0
