"""Tests the marker detection script and the marker positions of the GelSight sensor cfg.

Run with the Isaac Lab python:  python -m pytest source/tacex/test/test_marker_detection.py -v
"""

import contextlib

from isaaclab.app import launch_simulation

simulation = contextlib.ExitStack()
simulation.enter_context(launch_simulation(None, {"headless": True, "enable_cameras": True}))

"""Rest everything follows."""

import importlib.util
import json
import numpy as np
from pathlib import Path

import cv2
import pytest

from tacex import GelMarkerCfg
from tacex.simulation_approaches.fots.sim import MarkerMotion

SCRIPT = Path(__file__).parents[3] / "scripts" / "tools" / "detect_marker_positions.py"
spec = importlib.util.spec_from_file_location("detect_marker_positions", SCRIPT)
script = importlib.util.module_from_spec(spec)
spec.loader.exec_module(script)


def _marker_image(width=320, angle_deg=0.0, radius=6.0, seed=0):
    """Tactile-like image (shaded, noisy gel with dark markers of 7 x 9) and the true marker centers, row-major."""
    rng = np.random.default_rng(seed)
    scale = width / 320
    height = round(240 * scale)
    angle = np.deg2rad(angle_deg)
    rot = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    grid = np.array([(x, y) for y in np.linspace(24, 216, 7) for x in np.linspace(28, 292, 9)])
    grid = grid + rng.uniform(-1.0, 1.0, grid.shape)
    centers = ((grid - (160, 120)) @ rot.T + (160, 120)) * scale

    xx, yy = np.meshgrid(np.arange(width), np.arange(height))
    shading = 0.7 + 0.3 * np.exp(-((xx - width / 2) ** 2 + (yy - height / 2) ** 2) / (120 * scale) ** 2)
    image = shading[..., None] * np.array([150.0, 130.0, 120.0])
    for x, y in centers:
        coverage = np.clip(radius * scale + 0.5 - np.hypot(xx - x, yy - y), 0.0, 1.0)[..., None]
        image = image * (1 - coverage) + 30.0 * coverage
        cv2.circle(image, (round(x + 1), round(y)), 1, (160.0, 160.0, 160.0), -1)  # reflection inside the marker
    image += rng.normal(0.0, 2.0, image.shape)
    return np.clip(image, 0, 255).astype(np.uint8), centers


@pytest.mark.parametrize("width, angle_deg, radius", [(320, 0.0, 6.0), (320, 6.0, 4.0), (640, -5.0, 8.0)])
def test_detects_all_markers_in_row_major_order(width, angle_deg, radius):
    image, centers = _marker_image(width, angle_deg, radius)
    detected = script.detect_markers(image)
    assert detected.shape == centers.shape
    assert np.linalg.norm(detected - centers, axis=1).max() < 1.0 * width / 320


def test_no_markers_on_plain_gel():
    assert len(script.detect_markers(np.full((240, 320, 3), 120, np.uint8))) == 0


def test_sensor_cfg_marker_positions(tmp_path):
    assert GelMarkerCfg().get_positions() is None

    cfg = GelMarkerCfg(positions=[(10.0, 20.0), (30.0, 40.0)])
    positions, res = cfg.get_positions()
    assert res == (320, 240) and np.allclose(positions, [[10, 20], [30, 40]])
    positions, res = cfg.get_positions((640, 120))
    assert res == (640, 120) and np.allclose(positions, [[20, 10], [60, 20]])

    path = tmp_path / "markers.json"
    path.write_text(json.dumps({"img_res": [640, 480], "positions": [[100, 200]]}))
    positions, res = GelMarkerCfg(positions=str(path)).get_positions((320, 240))
    assert res == (320, 240) and np.allclose(positions, [[50, 100]])


def test_sensor_cfg_marker_image(tmp_path):
    image, centers = _marker_image(width=640)
    path = tmp_path / "markers.png"
    cv2.imwrite(str(path), image)
    positions, res = GelMarkerCfg(positions=str(path), grid=(7, 9)).get_positions((320, 240))
    assert res == (320, 240) and np.linalg.norm(positions - centers / 2, axis=1).max() < 1.0

    with pytest.raises(ValueError, match="Expected 9 x 11"):
        GelMarkerCfg(positions=str(path), grid=(9, 11)).get_positions()
    with pytest.raises(ValueError, match="Cannot read"):
        GelMarkerCfg(positions=str(tmp_path / "missing.png")).get_positions()
    cv2.imwrite(str(path), np.full((240, 320, 3), 120, np.uint8))
    with pytest.raises(ValueError, match="No markers"):
        GelMarkerCfg(positions=str(path)).get_positions()


def test_sensor_cfg_fit_appearance(tmp_path):
    # dots of radius 7 px (at 320 px width) with color (30, 30, 30) / 255
    image, _ = _marker_image(width=640, radius=7.0)
    path = tmp_path / "markers.png"
    cv2.imwrite(str(path), image)
    cfg = GelMarkerCfg(positions=str(path))
    values = cfg.fit_appearance()
    assert abs(values["radius_px"] - 7.0) < 0.4 and values["softness_px"] < 0.7
    assert np.allclose(values["color"], 30 / 255, atol=0.03)
    assert cfg.image.radius_px == values["radius_px"] and cfg.image.color == values["color"]
    # an own image, positions given otherwise
    assert GelMarkerCfg().fit_appearance(str(path)) == values

    with pytest.raises(ValueError, match="Cannot read"):
        GelMarkerCfg().fit_appearance()


def test_fit_fails_on_blurred_image():
    image, centers = _marker_image()
    with pytest.raises(ValueError, match="dot fit failed"):
        script.marker_detection.fit_marker_appearance(cv2.GaussianBlur(image, (0, 0), 5.0), centers)


def test_fots_uses_marker_positions():
    positions = np.array([[40.5, 50.0], [100.0, 120.0], [300.0, 200.0]])
    motion = MarkerMotion(np.zeros((240, 320, 3)), lamb=[0.00125, 0.00021, 0.00038], marker_positions=positions)
    flat = np.zeros((240, 320))
    x, y = motion.marker_sim(flat, flat, [])
    assert np.allclose(np.stack([x, y], axis=-1).reshape(-1, 2), positions)

    depth, contact = flat.copy(), flat.copy()
    depth[110:131, 90:111], contact[110:131, 90:111] = 500.0, 1.0  # pressed in around the second marker
    depth[120, 80], contact[120, 80] = 500.0, 1.0
    x, y = motion.marker_sim(depth, contact, [])
    moved = np.linalg.norm(np.stack([x, y], axis=-1).reshape(-1, 2) - positions, axis=1)
    assert x.shape == (1, len(positions)) and np.isfinite(moved).all()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
