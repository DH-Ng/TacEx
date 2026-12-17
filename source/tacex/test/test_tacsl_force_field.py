"""Tests the force field output of the TacSL simulation approach (Isaac Lab's TacSL force field in TacEx).

Controlled scene (one module-scoped stage), per env:

- a GelSight sensor body (bare Xform; the sensor only needs it for its camera, which this test does not use)
- the gelpad: a kinematic box mesh (rigid body) whose contact surface lies at z = GEL_TOP_Z, outward normal +z
- the contact object: a kinematic sphere with an SDF collision mesh, pressed PRESS_M into the gelpad in contact
  envs and far away in the no-contact env

Nothing moves, so every tactile point's penetration depth is known analytically: max(0, r - |p - c|).

Run with the Isaac Lab python:  python -m pytest source/tacex/test/test_tacsl_force_field.py -v
"""

import contextlib

from isaaclab.app import launch_simulation

simulation = contextlib.ExitStack()
simulation.enter_context(launch_simulation(None, {"headless": True, "enable_cameras": True}))

"""Rest everything follows."""

import torch

import pytest
from pxr import Gf, UsdGeom

import isaaclab.sim as sim_utils
from isaaclab.sim import schemas

from tacex import GelMarkerCfg, GelSightSensor
from tacex.simulation_approaches.tacsl.tacsl_sim import TacSLSimulator  # not via the package: no silent ImportError
from tacex.simulation_approaches.tacsl.tacsl_sim_cfg import TacSLForceFieldCfg

from tacex_assets.sensors.gelsight_mini.gsmini_tacsl import GELSIGHT_MINI_TACSL_CFG, GELSIGHT_MINI_TACSL_SIM_CFG

DT = 0.01
NUM_WARMUP_STEPS = 3

GEL_SIZE = (0.025, 0.020, 0.004)  # (x, y, thickness) [m]
GEL_TOP_Z = 0.028  # contact surface, same as the GelSight Mini's undeformed gel surface
SPHERE_RADIUS = 0.005
PRESS_M = 0.001
ARRAY_SIZE = (10, 12)
MARGIN = 0.002

CONTACT_ENVS = (0, 1)
NO_CONTACT_ENV = 2
NUM_ENVS = 3

# markers (x, y) in the 320x240 camera image: around the image center (= above the sphere), and one outside the view
MARKERS_PX = [(160.0, 120.0), (185.0, 120.0), (160.0, 145.0), (135.0, 120.0), (160.0, 95.0), (-200.0, -200.0)]
MARKER_SENSORS = []  # created by the scene fixture, before the simulation starts

DEPTH_TOL_M = 2e-4  # SDF resolution and sphere tessellation
SPHERE_CENTER_Z = GEL_TOP_Z + SPHERE_RADIUS - PRESS_M

# the same sphere again, as a unit mesh which is scaled, shifted and rotated relative to its rigid body
SCALED_MESH_OFFSET = (0.002, -0.001, 0.003)  # mesh origin in the body frame [m]
SCALED_SENSORS = []  # created by the scene fixture


def _build_scene():
    gel_cfg = sim_utils.MeshCuboidCfg(
        size=GEL_SIZE,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True, disable_gravity=True),
        mass_props=sim_utils.MassPropertiesCfg(mass=0.01),
    )
    sphere_cfg = sim_utils.MeshSphereCfg(
        radius=SPHERE_RADIUS,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True, disable_gravity=True),
        mass_props=sim_utils.MassPropertiesCfg(mass=0.01),
        collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=True),
    )
    for env_id in range(NUM_ENVS):
        env = f"/World/envs/env_{env_id}"
        sim_utils.create_prim(env, "Xform", translation=(env_id * 1.0, 0.0, 0.0))
        sim_utils.create_prim(f"{env}/Sensor", "Xform")
        sim_utils.create_prim(f"{env}/MarkerSensor", "Xform")
        sim_utils.create_prim(f"{env}/ScaledSensor", "Xform")
        gel_cfg.func(f"{env}/Gelpad", gel_cfg, translation=(0.0, 0.0, GEL_TOP_Z - GEL_SIZE[2] / 2))
        sphere_z = SPHERE_CENTER_Z if env_id in CONTACT_ENVS else 0.1
        sphere_cfg.func(f"{env}/Object", sphere_cfg, translation=(0.0, 0.0, sphere_z))
        # TacSL queries the object's SDF; mesh spawners only set analytic approximations
        schemas.define_mesh_collision_properties(
            f"{env}/Object/geometry/mesh", sim_utils.SDFMeshPropertiesCfg(sdf_resolution=256)
        )
        _spawn_scaled_sphere(f"{env}/ScaledObject", sphere_z)


def _spawn_scaled_sphere(path: str, center_z: float):
    """The contact sphere at the same place as ``Object``, with a mesh transform between mesh and rigid body."""
    center = (0.0, 0.0, center_z)  # relative to the env
    unit_cfg = sim_utils.MeshSphereCfg(
        radius=0.5,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True, disable_gravity=True),
        mass_props=sim_utils.MassPropertiesCfg(mass=0.01),
        collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=True),
    )
    body_pos = tuple(c - o for c, o in zip(center, SCALED_MESH_OFFSET, strict=True))
    unit_cfg.func(path, unit_cfg, translation=body_pos)
    mesh = sim_utils.get_current_stage().GetPrimAtPath(f"{path}/geometry/mesh")
    rotation = Gf.Rotation(Gf.Vec3d(1.0, 1.0, 0.0).GetNormalized(), 60.0).GetQuat()
    sim_utils.standardize_xform_ops(
        mesh, translation=SCALED_MESH_OFFSET, scale=(2 * SPHERE_RADIUS,) * 3, orientation=None
    )
    mesh.GetAttribute("xformOp:orient").Set(Gf.Quatd(rotation))
    transform = UsdGeom.XformCache().GetLocalTransformation(mesh)[0]
    assert abs(transform.ExtractTranslation()[2] - SCALED_MESH_OFFSET[2]) < 1e-9
    assert abs(Gf.Transform(transform).GetScale()[0] - 2 * SPHERE_RADIUS) < 1e-6, "mesh transform not applied"
    schemas.define_mesh_collision_properties(
        f"{path}/geometry/mesh", sim_utils.SDFMeshPropertiesCfg(sdf_resolution=256)
    )


def _sensor_cfg(
    prim_name="Sensor", data_types=("force_field", "force_field_image"), marker_positions=None, contact="Object"
):
    tacsl_cfg = GELSIGHT_MINI_TACSL_SIM_CFG.replace(
        force_field=TacSLForceFieldCfg(
            elastomer_prim_path_expr="{ENV_REGEX_NS}/Gelpad",
            contact_object_prim_path_expr=f"{{ENV_REGEX_NS}}/{contact}",
            contact_normal_local=(0.0, 0.0, 1.0),
            tactile_array_size=ARRAY_SIZE,
            tactile_margin=MARGIN,
        )
    )
    return GELSIGHT_MINI_TACSL_CFG.replace(
        prim_path=f"/World/envs/env_[^/]+/{prim_name}",
        optical_sim_cfg=None,
        force_field_sim_cfg=tacsl_cfg,
        data_types=list(data_types),
        marker_cfg=GelMarkerCfg(positions=marker_positions),
        debug_vis=False,
    )


@pytest.fixture(scope="module")
def scene():
    sim_utils.create_new_stage()
    sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=DT, device="cuda"))
    _build_scene()
    sensor = GelSightSensor(_sensor_cfg())
    marker_cfg = _sensor_cfg("MarkerSensor", ("marker_force", "force_field_image"), MARKERS_PX)
    MARKER_SENSORS.append(GelSightSensor(marker_cfg))
    SCALED_SENSORS.append(GelSightSensor(_sensor_cfg("ScaledSensor", ("force_field",), contact="ScaledObject")))
    sim.reset()
    for _ in range(NUM_WARMUP_STEPS):
        sim.step()
        sensor.update(DT, force_recompute=True)
    yield sim, sensor
    # no stage teardown (see test_simulation_approaches.py)


def _refresh(sim, sensor):
    sim.step()
    sensor.update(DT, force_recompute=True)
    return sensor.data.output["force_field"]


def _expected_depth(points_pos_w: torch.Tensor) -> torch.Tensor:
    """Analytic penetration depth of every tactile point for the sphere of its env (world frame)."""
    env_x = torch.arange(NUM_ENVS, device=points_pos_w.device, dtype=points_pos_w.dtype) * 1.0
    centers = torch.zeros(NUM_ENVS, 3, device=points_pos_w.device)
    centers[:, 0] = env_x
    centers[:, 2] = torch.tensor([SPHERE_CENTER_Z if e in CONTACT_ENVS else 0.1 for e in range(NUM_ENVS)])
    dist = (points_pos_w - centers[:, None, :]).norm(dim=-1)
    return (SPHERE_RADIUS - dist).clamp(min=0.0)


def test_simulator_and_output_shapes(scene):
    _, sensor = scene
    assert type(sensor.force_field_simulator) is TacSLSimulator
    assert sensor.optical_simulator is None
    out = sensor.data.output["force_field"]
    num_pts = ARRAY_SIZE[0] * ARRAY_SIZE[1]
    assert out["points_pos_w"].shape == (NUM_ENVS, num_pts, 3)
    assert out["penetration_depth"].shape == (NUM_ENVS, num_pts)
    assert out["normal_force"].shape == (NUM_ENVS, num_pts)
    assert out["shear_force"].shape == (NUM_ENVS, num_pts, 2)
    for value in out.values():
        assert torch.isfinite(value).all()


def test_tactile_points_on_gel_surface(scene):
    sim, sensor = scene
    pts = _refresh(sim, sensor)["points_pos_w"]
    # all points on the contact surface, inside the gelpad minus the margin
    assert torch.allclose(pts[..., 2], torch.full_like(pts[..., 2], GEL_TOP_Z), atol=1e-5)
    env_x = torch.arange(NUM_ENVS, device=pts.device, dtype=pts.dtype)[:, None]
    local_x, local_y = pts[..., 0] - env_x, pts[..., 1]
    assert local_x.abs().max() <= GEL_SIZE[0] / 2 - MARGIN + 1e-6
    assert local_y.abs().max() <= GEL_SIZE[1] / 2 - MARGIN + 1e-6
    # grid is centered on the gelpad
    assert local_x.mean().abs() < 1e-5 and local_y.mean().abs() < 1e-5


def test_penetration_matches_geometry(scene):
    sim, sensor = scene
    out = _refresh(sim, sensor)
    depth, expected = out["penetration_depth"], _expected_depth(out["points_pos_w"])
    assert (depth[NO_CONTACT_ENV] == 0).all()
    for env_id in CONTACT_ENVS:
        assert depth[env_id].max() > 0.5 * PRESS_M, f"env {env_id}: no penetration detected"
        assert torch.allclose(depth[env_id], expected[env_id], atol=DEPTH_TOL_M)


def test_forces(scene):
    sim, sensor = scene
    out = _refresh(sim, sensor)
    depth, normal, shear = out["penetration_depth"], out["normal_force"], out["shear_force"]
    k_n = sensor.force_field_simulator.cfg.force_field.normal_contact_stiffness

    in_contact = depth > 0
    # normal force only where the point penetrates, |F_n| <= k_n * depth (= at points right below the sphere)
    assert (normal[~in_contact] == 0).all()
    assert (normal[in_contact].abs() <= k_n * depth[in_contact] + 1e-9).all()
    deepest = depth.argmax(dim=1)
    for env_id in CONTACT_ENVS:
        assert normal[env_id, deepest[env_id]].abs().item() == pytest.approx(
            k_n * depth[env_id, deepest[env_id]].item(), rel=0.05
        )
    # all normal forces push in the same direction (into the gelpad)
    assert (torch.sign(normal[in_contact]) == torch.sign(normal[in_contact][0])).all()
    # nothing moves -> no friction: the whole force is the penalty force k_n * depth along the sphere's surface
    # normal. TacSL's "shear" is the in-plane part of that force (non-zero where the sphere surface is tilted).
    magnitude = torch.sqrt(normal**2 + (shear**2).sum(-1))
    assert torch.allclose(magnitude[in_contact], k_n * depth[in_contact], rtol=1e-3, atol=1e-9)
    assert (shear[~in_contact] == 0).all()


def test_reset_is_per_env(scene):
    sim, sensor = scene
    out = _refresh(sim, sensor)
    before = {k: v.clone() for k, v in out.items()}
    reset_env, kept_env = CONTACT_ENVS

    sensor.reset(env_ids=[reset_env])
    after = sensor._data.output["force_field"]

    assert after is out  # same dict and tensors (updated in place)
    for key in ("penetration_depth", "normal_force", "shear_force"):
        assert (after[key][reset_env] == 0).all(), key
        assert torch.equal(after[key][kept_env], before[key][kept_env]), key
    # the next update recomputes the reset env from the (unchanged) scene
    out = _refresh(sim, sensor)
    assert torch.allclose(out["penetration_depth"][reset_env], before["penetration_depth"][reset_env])


def test_scaled_contact_mesh(scene):
    """A contact mesh with scale, offset and rotation relative to its body gives the same forces."""
    sim, sensor = scene
    out = _refresh(sim, sensor)
    SCALED_SENSORS[0].update(DT, force_recompute=True)
    scaled = SCALED_SENSORS[0].data.output["force_field"]

    expected = _expected_depth(scaled["points_pos_w"])
    assert torch.allclose(scaled["penetration_depth"], expected, atol=DEPTH_TOL_M)
    for env_id in CONTACT_ENVS:
        assert scaled["penetration_depth"][env_id].max() > 0.5 * PRESS_M
    assert (scaled["penetration_depth"][NO_CONTACT_ENV] == 0).all()
    # forces (and with them the surface normals) agree up to the tessellation of the rotated mesh
    tolerance = DEPTH_TOL_M * sensor.force_field_simulator.cfg.force_field.normal_contact_stiffness
    for key in ("normal_force", "shear_force"):
        assert torch.allclose(scaled[key], out[key], atol=tolerance), key


def test_force_field_image(scene):
    """Debug image: layout, colors and arrow directions (the sphere pushes the points away from its center)."""
    sim, sensor = scene
    out = _refresh(sim, sensor)
    simulator = sensor.force_field_simulator
    rows, cols = ARRAY_SIZE
    cell = simulator.cfg.force_field.vis_cell_size

    images = sensor.data.output["force_field_image"]
    # body x (grid rows) is horizontal in the camera image
    assert images.shape == (NUM_ENVS, cols * cell, rows * cell, 3)
    assert images.min() == 0 and images.max() <= 1
    assert images[CONTACT_ENVS[0], ..., 0].max() > 0.5, "no red (normal force) in a contact env"
    no_contact = images[NO_CONTACT_ENV]
    assert no_contact[..., 0].max() == 0 and no_contact[..., 1].max() == 1  # only green

    reset_env, kept_env = CONTACT_ENVS
    before = images.clone()
    sensor.reset(env_ids=[reset_env])
    after = sensor._data.output["force_field_image"]
    assert torch.equal(after[reset_env], no_contact) and torch.equal(after[kept_env], before[kept_env])
    out = _refresh(sim, sensor)

    # the grid directions of the image match the positions of the points (rows: body x, cols: body y)
    pts = out["points_pos_w"][CONTACT_ENVS[0]].view(rows, cols, 3)
    assert (pts[1:, :, 0] > pts[:-1, :, 0]).all() and (pts[:, 1:, 1] > pts[:, :-1, 1]).all()
    shear = out["shear_force"][CONTACT_ENVS[0]] @ simulator._force_field.shear_to_grid.T
    outward = pts.view(-1, 3)[:, :2] - pts.view(-1, 3)[:, :2].mean(0)  # sphere is centered on the grid
    in_contact = out["penetration_depth"][CONTACT_ENVS[0]] > 0
    assert ((shear * outward).sum(-1)[in_contact] > 0).all()

    # the image is laid out like the camera image: points move right along its width and down along its height
    right, down, _, _ = simulator._camera_in_body(sim_utils.find_first_matching_prim("/World/envs/env_0/Gelpad"))
    laid_out = simulator._force_field._tactile_pos_local[simulator._image_point_ids]
    assert ((laid_out[:, 1:] - laid_out[:, :-1]) @ right > 0).all()
    assert ((laid_out[1:] - laid_out[:-1]) @ down > 0).all()
    shear_image = out["shear_force"][CONTACT_ENVS[0]] @ simulator._shear_to_image.T
    outward_image = torch.stack([outward @ down[:2], outward @ right[:2]], dim=-1)
    assert ((shear_image * outward_image).sum(-1)[in_contact] > 0).all()


def test_force_field_image_only(scene):
    """The image output does not need the force_field output."""
    _, sensor = scene
    simulator = sensor.force_field_simulator
    buffers = simulator._output_buffers
    values = buffers.pop("force_field")
    try:
        buffers["force_field_image"].zero_()
        simulator.force_field_simulation()
        assert buffers["force_field_image"][CONTACT_ENVS[0], ..., 0].max() > 0.5
        sensor.cfg.data_types.remove("force_field")
        assert simulator.force_field_enabled
    finally:
        buffers["force_field"] = values
        if "force_field" not in sensor.cfg.data_types:
            sensor.cfg.data_types.append("force_field")


def test_marker_force(scene):
    """Per marker forces in camera image axes: the sphere below the image center pushes the markers outward."""
    sim, _ = scene
    sensor = MARKER_SENSORS[0]
    sim.step()
    sensor.update(DT, force_recompute=True)
    forces = sensor.data.output["marker_force"]
    assert forces.shape == (NUM_ENVS, len(MARKERS_PX), 3)
    assert (forces[NO_CONTACT_ENV] == 0).all()
    center, right, down, left, up, outside = forces[CONTACT_ENVS[0]]
    assert (outside == 0).all()
    assert (forces[CONTACT_ENVS[0], :5, 2] > 0).all() and (forces[..., 2] <= 1).all()
    assert center[2] > right[2] and center[:2].norm() < 0.3 * right[:2].norm()
    for marker, axis, sign in ((right, 0, 1), (down, 1, 1), (left, 0, -1), (up, 1, -1)):
        assert sign * marker[axis] > 0 and marker[axis].abs() > 3 * marker[1 - axis].abs()

    image = sensor.data.output["force_field_image"]
    assert image.shape == (NUM_ENVS, 240, 320, 3)
    assert image[CONTACT_ENVS[0], 120, 160, 0] > 0 and image[NO_CONTACT_ENV, ..., 0].max() == 0
    assert (image[NO_CONTACT_ENV, 120, 160] == torch.tensor([0.0, 1.0, 0.0], device=image.device)).all()

    sensor.reset(env_ids=[CONTACT_ENVS[0]])
    assert (sensor._data.output["marker_force"][CONTACT_ENVS[0]] == 0).all()
    assert (sensor._data.output["marker_force"][CONTACT_ENVS[1]] != 0).any()


def test_flat_gelpad_needs_contact_normal(scene):
    """Without contact_normal_local the contact side of a flat gelpad cannot be detected: clear error."""
    _, sensor = scene
    simulator = sensor.force_field_simulator
    ff = simulator._force_field
    original = ff.cfg
    ff.cfg = original.replace(contact_normal_local=None)
    try:
        with pytest.raises(ValueError, match="contact_normal_local"):
            ff._generate_tactile_points(list(ARRAY_SIZE), MARGIN, visualize=False)
    finally:
        ff.cfg = original
        ff._generate_tactile_points(list(ARRAY_SIZE), MARGIN, visualize=False)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
