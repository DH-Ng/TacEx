"""Integration tests for the GelSight simulation approaches.

One scene is built for the whole module (one sim/stage, one RTX start-up). It is fully controlled, with no robot
and no physics contact:

- every approach gets its own group of ``NUM_ENVS`` sensor bodies (bare Xforms at ``/World/<approach>/env_i``);
  the GelSight sensor spawns its depth camera as a child, looking along +Z
  (camera_rot_offset = 180 deg about X, OpenGL convention).
- the undeformed gelpad surface lies at ``get_gel_surface_to_camera_distance_m()`` (gelpad underside distance +
  gelpad height) in front of the camera.
- "contact" envs get a visual-only sphere that penetrates the gelpad surface by ``INDENTATION_MM``;
  the "no contact" env has no indenter.

Since nothing moves, the expected height map/indentation per env is known exactly, which lets us check each
approach (outputs, contact vs. no contact) and the per-env reset behaviour.

Note:
    The scene is shared on purpose. Tearing down a stage with a live GelSightSensor and building a new one crashes
    Kit: `GelSightSensor._invalidate_initialize_callback` calls `camera.__del__()` explicitly, and the camera's
    destructor runs again when the object is garbage collected later.

Run with the Isaac Lab python:
    python -m pytest source/tacex/test/test_simulation_approaches.py -v
"""

import contextlib

from isaaclab.app import launch_simulation

# launch omniverse app (cameras are required for the sensor's depth camera)
simulation = contextlib.ExitStack()
simulation.enter_context(launch_simulation(None, {"headless": True, "enable_cameras": True}))

"""Rest everything follows."""

import numpy as np
import torch

import cv2
import pytest
import warp as wp

import isaaclab.sim as sim_utils

from tacex import GelMarkerCfg, GelSightLatencyCfg, GelSightSensor, GelSightSensorCfg
from tacex.simulation_approaches.contact import ContactRandomizationCfg, ContactSimulatorCfg
from tacex.simulation_approaches.experimental.pix2pix import Pix2PixSimulator
from tacex.simulation_approaches.fots import FOTSMarkerSimulator
from tacex.simulation_approaches.gpu_taxim import TaximSimulator
from tacex.simulation_approaches.tacsl.tacsl_sim import TacSLSimulator  # not via the package: no silent ImportError
from tacex.utils import TactileImageAugmentation
from tacex.utils import render_marker_image

from tacex_assets.sensors.gelsight_mini import (
    GELSIGHT_MINI_PIX2PIX_CFG,
    GELSIGHT_MINI_TAXIM_CFG,
    GELSIGHT_MINI_TAXIM_FOTS_CFG,
)
from tacex_assets.sensors.gelsight_mini.gsmini_tacsl import GELSIGHT_MINI_TACSL_CFG

DEVICE = "cuda"
DT = 0.01
NUM_WARMUP_STEPS = 5  # RTX needs a few frames before the depth buffers are valid

INDENTATION_MM = 1.0
INDENTATION_TOL_MM = 0.15
INDENTER_RADIUS_M = 0.003

# env layout per approach: env 0 = no contact, env 1 & 2 = identical contact
NUM_ENVS = 3
NO_CONTACT_ENV = 0
CONTACT_ENVS = (1, 2)

CAMERA_CFG = GelSightSensorCfg.SensorCameraCfg(
    prim_name="Camera",
    update_period=0,
    resolution=(320, 240),
    data_types=["depth"],
    clipping_range_m=(0.024, 0.029),
)

CONTACT_MIN_CHANGED_PX = 0.02
"""Min. fraction of changed pixels for a contact to count as visible."""

SAME_MAX_CHANGED_PX = 0.005
"""Max. fraction of changed pixels for two images of the same scene."""

SENTINEL = -1.0
"""Marker value written into a non-reset env's output buffer, to detect writes by ``reset``."""


"""
Sensor configs (one per approach).
"""


def _cfg(base_cfg: GelSightSensorCfg, group: str, **overrides) -> GelSightSensorCfg:
    cfg = base_cfg.replace(
        prim_path=f"/World/{group}/env_[^/]+/Sensor", sensor_camera_cfg=CAMERA_CFG, debug_vis=False, device=DEVICE
    )
    return cfg.replace(**overrides) if overrides else cfg


SENSOR_CFGS: dict[str, GelSightSensorCfg] = {
    "taxim": _cfg(GELSIGHT_MINI_TAXIM_CFG, "taxim", data_types=["tactile_rgb", "height_map"]),
    "pix2pix": _cfg(GELSIGHT_MINI_PIX2PIX_CFG, "pix2pix", data_types=["tactile_rgb", "height_map"]),
    "tacsl": _cfg(GELSIGHT_MINI_TACSL_CFG, "tacsl", data_types=["tactile_rgb", "height_map"]),
    "fots": _cfg(
        GELSIGHT_MINI_TAXIM_FOTS_CFG,
        "fots",
        marker_motion_sim_cfg=GELSIGHT_MINI_TAXIM_FOTS_CFG.marker_motion_sim_cfg.replace(
            # the tests press without rotation: only the dilation moves markers, which is tiny at the default gain
            dilate_scale=0.1,
        ),
        data_types=["tactile_rgb", "marker_motion", "marker_motion_image", "height_map"],
    ),
}

LATENCY_CFG = _cfg(
    GELSIGHT_MINI_TAXIM_CFG,
    "latency",
    data_types=["tactile_rgb", "height_map", "camera_depth"],
    update_period=0.0,
    latency=GelSightLatencyCfg(lag_range=(0, 2), data_types=["height_map", "camera_depth"]),
)

CONTACT_CFG = _cfg(
    GELSIGHT_MINI_TAXIM_CFG,
    "contact",
    data_types=["contact_depth", "contact_mask"],
    optical_sim_cfg=None,
    compute_indentation_depth_class="default",
    contact_sim_cfg=ContactSimulatorCfg(threshold_mm=0.2, device=DEVICE),
)

# fixed ranges, so that the expected outputs are known
AUGMENTATION_CFG = _cfg(
    SENSOR_CFGS["fots"],
    "augmentation",
    marker_cfg=GelMarkerCfg(augmentation=GelMarkerCfg.MarkerAugmentationCfg(offset_y_px=(3.0, 3.0))),
    tactile_image_augmentation=GelSightSensorCfg.TactileImageAugmentationCfg(
        brightness=(0.1, 0.1), shift_x_px=(5.0, 5.0)
    ),
)

OPTICAL_APPROACHES = {"taxim": TaximSimulator, "pix2pix": Pix2PixSimulator, "tacsl": TacSLSimulator}


"""
Helpers.
"""


def _build_group(group_idx: int, group: str, cfg: GelSightSensorCfg):
    """Spawns NUM_ENVS sensor bodies for one approach, plus an indenter sphere in every contact env."""
    gelpad_surface_z = cfg.get_gel_surface_to_camera_distance_m()
    indenter_center_z = gelpad_surface_z - INDENTATION_MM / 1000.0 + INDENTER_RADIUS_M
    indenter_cfg = sim_utils.SphereCfg(
        radius=INDENTER_RADIUS_M,
        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.8, 0.2, 0.2)),
    )
    for env_id in range(NUM_ENVS):
        # 1 m apart, so no indenter is visible in another sensor's camera
        env_path = f"/World/{group}/env_{env_id}"
        sim_utils.create_prim(env_path, "Xform", translation=(env_id * 1.0, group_idx * 1.0, 0.0))
        sim_utils.create_prim(f"{env_path}/Sensor", "Xform", translation=(0.0, 0.0, 0.0))
        if env_id in CONTACT_ENVS:
            indenter_cfg.func(f"{env_path}/Indenter", indenter_cfg, translation=(0.0, 0.0, indenter_center_z))


def _refresh(sim: sim_utils.SimulationContext, sensor: GelSightSensor):
    """Renders a frame and recomputes the sensor outputs (undoes resets of previous tests)."""
    sim.step()
    sensor.update(DT, force_recompute=True)


def _changed_px(a: torch.Tensor, b: torch.Tensor, rel_thresh: float = 0.1) -> float:
    """Fraction of pixels whose value differs by more than ``rel_thresh`` of the image value range.

    Approach independent (works for [0,1] and [0,255] images). A pixel-fraction metric is used instead of a mean,
    because Taxim amplifies sub-micron height-map noise (from the depth camera) into a few isolated outlier pixels
    in flat regions (ill-defined gradient direction). Measured for a 1 mm sphere indentation at 320x240:
    contact vs. no contact ~6% changed pixels, two identical contact scenes ~0.01%.
    """
    scale = torch.clamp(torch.maximum(a.abs().max(), b.abs().max()), min=1e-6)
    return (((a.float() - b.float()).abs().amax(-1) / scale) > rel_thresh).float().mean().item()


"""
Fixtures.
"""

extra_sensors: dict[str, GelSightSensor] = {}
"""Latency and contact sensor, filled by :func:`scene`; kept apart from the sensors of the simulation approaches."""


@pytest.fixture(scope="module")
def scene():
    sim_utils.create_new_stage()
    sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=DT, device=DEVICE))
    for group_idx, (group, cfg) in enumerate(SENSOR_CFGS.items()):
        _build_group(group_idx, group, cfg)

    _build_group(len(SENSOR_CFGS), "latency", LATENCY_CFG)
    _build_group(len(SENSOR_CFGS) + 1, "contact", CONTACT_CFG)

    _build_group(len(SENSOR_CFGS) + 2, "augmentation", AUGMENTATION_CFG)

    sensors = {group: GelSightSensor(cfg) for group, cfg in SENSOR_CFGS.items()}
    latency_sensor = GelSightSensor(LATENCY_CFG)
    contact_sensor = GelSightSensor(CONTACT_CFG)
    augmentation_sensor = GelSightSensor(AUGMENTATION_CFG)
    sim.reset()
    for _ in range(NUM_WARMUP_STEPS):
        sim.step()
        for sensor in sensors.values():
            sensor.update(DT, force_recompute=True)

    extra_sensors["latency"] = latency_sensor
    extra_sensors["contact"] = contact_sensor
    extra_sensors["augmentation"] = augmentation_sensor
    yield sim, sensors
    # no stage teardown, see module docstring


"""
Sensor core (height map + indentation): the shared input of every approach.
"""


@pytest.mark.parametrize("group", SENSOR_CFGS.keys())
def test_sensor_initialized(scene, group):
    _, sensors = scene
    sensor = sensors[group]
    assert sensor.is_initialized
    assert sensor.num_instances == NUM_ENVS


@pytest.mark.parametrize("group", SENSOR_CFGS.keys())
def test_height_map_and_indentation(scene, group):
    sim, sensors = scene
    sensor, cfg = sensors[group], SENSOR_CFGS[group]
    _refresh(sim, sensor)

    height_map = sensor.data.output["height_map"]
    assert height_map.shape == (NUM_ENVS, CAMERA_CFG.resolution[1], CAMERA_CFG.resolution[0])
    assert torch.isfinite(height_map).all()
    # values in [-gelpad_height, 0] mm
    assert height_map.max() <= 0.0
    assert height_map.min() >= -cfg.gelpad_dimensions.height * 1000 - 1e-4

    depth = sensor.indentation_depth
    assert (height_map[NO_CONTACT_ENV] == 0).all()
    assert depth[NO_CONTACT_ENV].item() == pytest.approx(0.0, abs=1e-3)
    for env_id in CONTACT_ENVS:
        assert depth[env_id].item() == pytest.approx(INDENTATION_MM, abs=INDENTATION_TOL_MM)


def test_missing_sim_cfg_raises(scene):
    """Requesting an output without a simulator configured for it must fail at construction."""
    base = SENSOR_CFGS["taxim"]
    with pytest.raises(RuntimeError, match="tactile_rgb"):
        GelSightSensor(base.replace(optical_sim_cfg=None, data_types=["tactile_rgb"]))
    with pytest.raises(RuntimeError, match="marker_motion"):
        GelSightSensor(base.replace(data_types=["marker_motion"]))


"""
Optical approaches.
"""


@pytest.mark.parametrize("group", OPTICAL_APPROACHES.keys())
def test_optical_simulation(scene, group):
    sim, sensors = scene
    sensor, cfg = sensors[group], SENSOR_CFGS[group]
    _refresh(sim, sensor)

    assert type(sensor.optical_simulator) is OPTICAL_APPROACHES[group]

    img = sensor.data.output["tactile_rgb"]
    w, h = cfg.optical_sim_cfg.tactile_img_res
    assert img.shape == (NUM_ENVS, h, w, 3)
    assert torch.isfinite(img).all()

    no_contact = img[NO_CONTACT_ENV]
    for env_id in CONTACT_ENVS:
        changed = _changed_px(img[env_id], no_contact)
        assert changed > CONTACT_MIN_CHANGED_PX, f"env {env_id}: contact barely visible ({changed:.4f} changed px)"
    # identical scenes -> (nearly) identical images
    assert _changed_px(img[CONTACT_ENVS[0]], img[CONTACT_ENVS[1]]) < SAME_MAX_CHANGED_PX


@pytest.mark.parametrize("group", OPTICAL_APPROACHES.keys())
def test_optical_reset_is_per_env(scene, group):
    sim, sensors = scene
    sensor = sensors[group]
    _refresh(sim, sensor)

    buffer = sensor.data.output["tactile_rgb"]
    reset_env, kept_env = CONTACT_ENVS
    # sentinel: re-simulating an env would give bit-identical values, so mark the kept env to detect any write
    buffer[kept_env] = SENTINEL
    before = buffer.clone()

    sensor.reset(env_ids=[reset_env])
    after = sensor._data.output["tactile_rgb"]  # not `.data`, which would re-simulate

    # buffer is updated in place (references held by users stay valid)
    assert after.data_ptr() == buffer.data_ptr()
    # reset env shows the no-contact image
    assert _changed_px(after[reset_env], before[NO_CONTACT_ENV]) < SAME_MAX_CHANGED_PX
    # other envs are untouched
    assert (after[kept_env] == SENTINEL).all(), "reset wrote into an env that was not reset"
    assert torch.equal(after[NO_CONTACT_ENV], before[NO_CONTACT_ENV])
    assert sensor.indentation_depth[reset_env].item() == 0.0
    assert sensor.indentation_depth[kept_env].item() == pytest.approx(INDENTATION_MM, abs=INDENTATION_TOL_MM)


"""
Marker motion approaches.
"""


def test_fots_marker_motion(scene):
    sim, sensors = scene
    sensor, cfg = sensors["fots"], SENSOR_CFGS["fots"]
    _refresh(sim, sensor)

    assert type(sensor.marker_motion_simulator) is FOTSMarkerSimulator
    assert type(sensor.optical_simulator) is TaximSimulator

    markers = sensor.data.output["marker_motion"]
    num_markers = cfg.marker_motion_sim_cfg.marker_params.num_markers
    assert markers.shape == (NUM_ENVS, 2, num_markers, 2)
    assert torch.isfinite(markers).all()

    # initial marker positions are identical in every env
    assert torch.allclose(markers[:, 0], markers[0:1, 0].expand_as(markers[:, 0]))

    displacement = (markers[:, 1] - markers[:, 0]).norm(dim=-1)  # (num_envs, num_markers), in px
    assert displacement[NO_CONTACT_ENV].max() < 1e-4, "markers moved without contact"
    for env_id in CONTACT_ENVS:
        assert displacement[env_id].max() > 0.1, f"env {env_id}: markers did not move under contact"


def test_fots_reset_is_per_env(scene):
    sim, sensors = scene
    sensor = sensors["fots"]
    _refresh(sim, sensor)

    buffer = sensor.data.output["marker_motion"]
    reset_env, kept_env = CONTACT_ENVS
    buffer[kept_env] = SENTINEL  # see test_optical_reset_is_per_env
    before = buffer.clone()

    sensor.reset(env_ids=[reset_env])
    after = sensor._data.output["marker_motion"]

    assert after.data_ptr() == buffer.data_ptr()
    # reset env: current markers back at the initial positions, trajectory cleared
    assert torch.allclose(after[reset_env, 1], after[reset_env, 0])
    assert not sensor.marker_motion_simulator._has_start[reset_env]
    # other envs untouched
    assert (after[kept_env] == SENTINEL).all(), "reset wrote into an env that was not reset"
    assert torch.equal(after[NO_CONTACT_ENV], before[NO_CONTACT_ENV])
    assert sensor.marker_motion_simulator._has_start[kept_env]


def test_marker_motion_image(scene):
    sim, _ = scene
    sensor = scene[1]["fots"]
    _refresh(sim, sensor)

    output = sensor.data.output
    image, tactile_rgb = output["marker_motion_image"], output["tactile_rgb"]
    assert image.shape == tactile_rgb.shape
    # dots of the configured color at the current positions, the image is unchanged elsewhere
    res = sensor.cfg.marker_motion_sim_cfg.tactile_img_res
    x, y = output["marker_motion"][0, 1].round().long().unbind(-1)
    inside = (x >= 0) & (x < res[0]) & (y >= 0) & (y < res[1])
    assert inside.any()
    color = image.new_tensor(sensor.cfg.marker_cfg.image.color)
    assert (image[0, y[inside], x[inside]] - color).abs().max() < 0.02
    torch.testing.assert_close(image[:, 0, 0], tactile_rgb[:, 0, 0])

    # a reset env shows the markers without contact
    sensor.reset(torch.tensor([0], device=DEVICE))
    motion = output["marker_motion"][:1]
    torch.testing.assert_close(motion[:, 0], motion[:, 1])
    expected = render_marker_image(motion, output["tactile_rgb"][:1], res, sensor.cfg.marker_cfg.image)
    torch.testing.assert_close(output["marker_motion_image"][:1], expected)


def test_marker_image_is_fitted(tmp_path):
    image = np.full((240, 320, 3), 150, np.uint8)
    for y in range(30, 240, 40):
        for x in range(30, 320, 40):
            cv2.circle(image, (x, y), 8, (40, 40, 40), -1, cv2.LINE_AA)
    path = str(tmp_path / "markers.png")
    cv2.imwrite(path, image)
    default = GelMarkerCfg().image

    def create(**marker_cfg):
        cfg = SENSOR_CFGS["fots"].replace(marker_cfg=GelMarkerCfg(positions=path, **marker_cfg))
        sensor = GelSightSensor(cfg)
        # the given cfg is not modified
        assert cfg.marker_cfg.image.radius_px == default.radius_px
        return sensor.cfg.marker_cfg.image

    assert abs(create().radius_px - 8.2) < 0.5
    assert create(fit_image=False).radius_px == default.radius_px


def test_marker_motion_image_requires_marker_motion():
    cfg = LATENCY_CFG.replace(data_types=["marker_motion_image"], latency=None)
    with pytest.raises(RuntimeError, match="marker_motion"):
        GelSightSensor(cfg)


"""
Latency.
"""


def test_latency(scene, monkeypatch):
    sim, _ = scene
    sensor = extra_sensors["latency"]
    _refresh(sim, sensor)

    # height map of frame k: -0.1 * k mm everywhere
    frame = {"k": 0}

    def fake_height_map():
        sensor._data.output["height_map"] = torch.full_like(sensor._data.output["height_map"], -0.1 * frame["k"])

    monkeypatch.setattr(sensor, "_get_height_map", fake_height_map)

    def capture(k):
        frame["k"] = k
        sensor.update(DT, force_recompute=True)

    def shown():
        """Frame number of the published height map per env."""
        return (-sensor.data.output["height_map"][:, 0, 0] / 0.1).round().long().tolist()

    sensor.reset()
    assert ((sensor.latency_lags >= 0) & (sensor.latency_lags <= 2)).all()
    sensor.latency_lags[:] = torch.arange(NUM_ENVS, device=DEVICE)  # 0, 1, 2

    capture(1)
    assert shown() == [1, 1, 1]  # the first frame after a reset fills the history
    for k in range(2, 6):
        capture(k)
        assert shown() == [k, max(k - 1, 1), max(k - 2, 1)]
    # indentation depth is not delayed
    torch.testing.assert_close(sensor.indentation_depth, torch.full((NUM_ENVS,), 0.5, device=DEVICE))
    # reading again does not advance the history
    assert shown() == shown() == [5, 4, 3]
    assert sensor.data.output["camera_depth"].dtype == torch.uint8

    # only env 0 is due: the others keep their frame and their history
    frame["k"] = 6
    sensor._update_buffers_impl(wp.from_torch(torch.arange(NUM_ENVS, device=DEVICE) == 0))
    assert shown() == [6, 4, 3]
    capture(7)
    assert shown() == [7, 5, 4]

    # reset of one env
    sensor.reset(torch.tensor([2], device=DEVICE))
    sensor.latency_lags[2] = 2
    assert shown() == [7, 5, 0]
    capture(8)
    assert shown() == [8, 7, 8]
    capture(9)
    assert shown() == [9, 8, 8]


def test_latency_unknown_data_type_raises():
    cfg = LATENCY_CFG.replace(latency=GelSightLatencyCfg(data_types=["marker_motion"]))
    with pytest.raises(ValueError, match="marker_motion"):
        GelSightSensor(cfg)


"""
Augmentation.
"""


def test_sensor_augmentation(scene):
    sim, _ = scene
    sensor = extra_sensors["augmentation"]
    offset = torch.tensor([0.0, 3.0], device=DEVICE)
    # fixed ranges: the same transform as the one of the sensor
    augment = TactileImageAugmentation(sensor.cfg.tactile_image_augmentation, NUM_ENVS, DEVICE)

    def check():
        output = sensor.data.output
        motion, rgb = sensor.get_clean_output("marker_motion"), sensor.get_clean_output("tactile_rgb")
        # marker offset, then the shift of the image augmentation (in pixels of the image)
        res = sensor.cfg.marker_motion_sim_cfg.tactile_img_res
        shift = offset.new_tensor([5.0 * res[0] / rgb.shape[2], 0.0])
        torch.testing.assert_close(output["marker_motion"], motion + offset + shift)
        torch.testing.assert_close(sensor.marker_positions, (motion + offset + shift)[:, 1])
        torch.testing.assert_close(output["tactile_rgb"], augment(rgb))
        image = render_marker_image(motion + offset, rgb, res, sensor.cfg.marker_cfg.image)
        torch.testing.assert_close(output["marker_motion_image"], augment(image))

    # repeated updates do not add up the augmentation
    for _ in range(3):
        _refresh(sim, sensor)
        check()

    sensor.reset(env_ids=[CONTACT_ENVS[0]])
    check()
    # an update of the other envs keeps the augmented no-contact state of the reset env
    sensor._update_buffers_impl(wp.from_torch(torch.tensor([True, False, True], device=DEVICE)))
    check()


def test_sensor_augmentation_requires_output():
    cfg = LATENCY_CFG.replace(
        data_types=["height_map"],
        latency=None,
        tactile_image_augmentation=GelSightSensorCfg.TactileImageAugmentationCfg(),
    )
    with pytest.raises(RuntimeError, match="tactile_image_augmentation"):
        GelSightSensor(cfg)


def test_sensor_augmentation_rejects_double_shift():
    marker_cfg = GelMarkerCfg(augmentation=GelMarkerCfg.MarkerAugmentationCfg(offset_x_px=(1.0, 1.0)))
    with pytest.raises(RuntimeError, match="twice"):
        GelSightSensor(AUGMENTATION_CFG.replace(marker_cfg=marker_cfg))


"""
Contact outputs.
"""


def test_contact_outputs(scene):
    sim, _ = scene
    sensor = extra_sensors["contact"]
    _refresh(sim, sensor)

    height_map = sensor.data.output["height_map"].clone()
    depth, mask = sensor.data.output["contact_depth"], sensor.data.output["contact_mask"]
    assert depth.shape == mask.shape == height_map.shape
    expected = -height_map > 0.2
    torch.testing.assert_close(mask, expected.float())
    torch.testing.assert_close(depth, (-height_map) * expected)
    assert mask[NO_CONTACT_ENV].sum() == 0
    assert all(mask[env].sum() > 0 for env in CONTACT_ENVS)

    sensor.reset(torch.tensor([CONTACT_ENVS[0]], device=DEVICE))
    assert depth[CONTACT_ENVS[0]].sum() == 0 and mask[CONTACT_ENVS[0]].sum() == 0
    assert mask[CONTACT_ENVS[1]].sum() > 0


def test_contact_randomization(scene):
    sim, _ = scene
    sensor = extra_sensors["contact"]
    simulator = sensor.contact_simulator
    _refresh(sim, sensor)
    reference = sensor.data.output["contact_depth"].clone()
    height_map = sensor.data.output["height_map"].clone()

    original = simulator.cfg
    simulator.cfg = original.replace(randomization=ContactRandomizationCfg(gain=(2.0, 2.0), shift_x_px=(10.0, 10.0)))
    try:
        simulator._initialize_impl()
        _refresh(sim, sensor)
        # shifted by 10 px (towards lower columns) and scaled; the height map is not affected
        torch.testing.assert_close(
            sensor.data.output["contact_depth"][..., :-10], 2.0 * reference[..., 10:], atol=0.05, rtol=0.0
        )
        torch.testing.assert_close(sensor.data.output["height_map"], height_map, atol=0.01, rtol=0.0)

        for offset in (-0.1, 0.1):
            simulator.cfg = original.replace(randomization=ContactRandomizationCfg(gel_offset_mm=(offset, offset)))
            simulator._initialize_impl()
            _refresh(sim, sensor)
            height = sensor.data.output["height_map"]
            depth = torch.where(height < 0, offset - height, 0.0)
            expected = depth * (depth > original.threshold_mm)
            torch.testing.assert_close(sensor.data.output["contact_depth"], expected, atol=0.01, rtol=0.0)

        simulator.cfg = original.replace(dropout_prob=1.0)
        simulator._initialize_impl()
        _refresh(sim, sensor)
        assert sensor.data.output["contact_mask"].sum() == 0
    finally:
        simulator.cfg = original
        simulator._initialize_impl()


@pytest.mark.skip(reason="FEM (ManiSkill) approach needs a UIPC gelpad scene and only writes env 0 so far.")
def test_fem_marker_motion():
    pass


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
