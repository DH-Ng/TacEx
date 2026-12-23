"""Tests the FOTS marker motion. Needs no Isaac Sim:  python -m pytest source/tacex/test/test_fots_marker_motion.py"""

import importlib.util
import numpy as np
from pathlib import Path

import pytest
import torch

# loaded by path: importing the tacex package would need Isaac Lab
MODULE = Path(__file__).parents[1] / "tacex" / "simulation_approaches" / "fots" / "sim" / "marker_motion.py"
spec = importlib.util.spec_from_file_location("fots_marker_motion", MODULE)
marker_motion = importlib.util.module_from_spec(spec)
spec.loader.exec_module(marker_motion)

MARKERS = np.array([[190.0, 120.0], [160.0, 160.0], [100.0, 90.0]])
CENTRE = np.array([160.0, 120.0])


def displacement(traj, depth=0.0, **kwargs):
    """Marker displacement (M, 2) for a contact patch of ``depth`` mm around the image centre."""
    motion = marker_motion.MarkerMotion(
        np.zeros((240, 320, 3)), lamb=[0.00125, 0.00021, 0.00038], marker_positions=MARKERS, **kwargs
    )
    height, contact = np.zeros((240, 320)), np.zeros((240, 320))
    # around the first marker only, so that it pushes the others away
    height[110:131, 180:201], contact[110:131, 180:201] = depth, 1.0
    x, y = motion.marker_sim(height, contact, traj)
    return np.stack([x, y], axis=-1).reshape(-1, 2) - MARKERS


def test_press_without_motion_has_no_shear_or_twist():
    traj = [[0.0, 0.0, 0.3], [0.0, 0.0, 0.3]]
    assert np.allclose(displacement(traj), 0.0)


def test_twist_turns_markers_around_the_contact():
    theta = 0.2
    moved = displacement([[0.0, 0.0, 0.0], [0.0, 0.0, theta]])
    offset = MARKERS - CENTRE
    rotation = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
    falloff = np.exp(-0.00038 * np.sum(offset**2, axis=1))
    assert np.allclose(moved, (offset @ rotation.T - offset) * falloff[:, None], atol=1e-4)


@pytest.mark.parametrize("scale", [0.001, 0.01])
def test_dilation_scales_with_gain(scale):
    moved = displacement([], depth=1.0, dilate_scale=scale)
    reference = displacement([], depth=1.0, dilate_scale=1.0)
    assert np.linalg.norm(reference[1]) > 0
    assert np.allclose(moved, scale * reference, atol=3e-5)


def test_default_dilation_is_unchanged():
    # the depth used to be divided by 1000 inside the class
    assert np.allclose(displacement([], depth=1.0), displacement([], depth=1.0, dilate_scale=0.001))
    offset = MARKERS[1] - MARKERS[0]
    expected = 0.001 * offset * np.exp(-0.00125 * np.sum(offset**2))
    assert np.allclose(displacement([], depth=1.0)[1], expected, atol=3e-5)


def test_shear_follows_the_given_slide_and_is_capped():
    motion = marker_motion.MarkerMotion(
        np.zeros((240, 320, 3)), lamb=[0.00125, 0.00021, 0.00038], marker_positions=MARKERS, shear_max=20.0
    )
    contact = np.zeros((240, 320))
    contact[110:131, 180:201] = 1.0
    still = [[0.0, 0.0, 0.0]] * 2
    falloff = np.exp(-0.00021 * np.sum((MARKERS - CENTRE) ** 2, axis=1))[:, None]
    for slide, pixels in (([0.5, -0.25], np.array([0.5, -0.25]) * motion.mm2pix), ([5.0, 0.0], [20.0, 0.0]), ([3.0, -4.0], [12.0, -16.0])):
        x, y = motion.marker_sim(np.zeros((240, 320)), contact, still, slide)
        assert np.allclose(np.stack([x, y], axis=-1).reshape(-1, 2) - MARKERS, pixels * falloff, atol=3e-5)


def test_deformation_at_low_resolution_keeps_depth_and_area():
    height_map = torch.zeros((2, 240, 320))
    height_map[0, 100:140, 140:180] = -1.0  # one sensor in contact, one without
    seen = []

    def deform(h):
        seen.append(h)
        return h, h < 0

    deformed, mask = marker_motion.deform_at_resolution(deform, height_map, (80, 60))
    assert seen[0].shape == (2, 60, 80)
    assert deformed.shape == height_map.shape
    assert seen[0][0].min() == pytest.approx(-1.0)
    assert int(mask[0].sum()) == pytest.approx(1600, rel=0.1)
    assert not mask[1].any()
