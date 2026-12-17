"""Tests for the tactile image augmentation.

Run with the Isaac Lab python:
    python -m pytest source/tacex/test/test_image_augmentation.py -v
"""

import contextlib

from isaaclab.app import launch_simulation

# launch omniverse app (importing tacex needs it)
simulation = contextlib.ExitStack()
simulation.enter_context(launch_simulation(None, {"headless": True, "enable_cameras": True}))

"""Rest everything follows."""

import torch

import pytest

from tacex.utils import TactileImageAugmentation, TactileImageAugmentationCfg

NUM_ENVS = 4
H, W = 24, 32
DEVICES = ["cpu", "cuda:0"] if torch.cuda.is_available() else ["cpu"]

ALL_RANGES = dict(
    brightness=(-0.1, 0.1),
    contrast=(0.8, 1.2),
    saturation=(0.8, 1.2),
    channel_gain=(0.9, 1.1),
    gamma=(0.8, 1.25),
    shift_x_px=(-2.0, 2.0),
    shift_y_px=(-2.0, 2.0),
    rotation_deg=(-5.0, 5.0),
    scale=(0.95, 1.05),
    blur_sigma_px=(0.0, 1.0),
    noise_std=(0.0, 0.02),
)


def _make(device="cpu", **ranges):
    return TactileImageAugmentation(TactileImageAugmentationCfg(**ranges), NUM_ENVS, device)


def _dot(x, y):
    """Black images with one white pixel."""
    images = torch.zeros(NUM_ENVS, H, W, 3)
    images[:, y, x] = 1.0
    return images


@pytest.mark.parametrize("device", DEVICES)
def test_all_augmentations_output(device):
    images = torch.rand(NUM_ENVS, H, W, 3, device=device)
    original = images.clone()
    out = _make(device, **ALL_RANGES)(images)
    assert out.shape == images.shape and out.dtype == images.dtype and out.device == images.device
    assert torch.isfinite(out).all() and out.min() >= 0.0 and out.max() <= 1.0
    assert torch.equal(images, original)
    assert not torch.allclose(out, images)


def test_disabled_is_identity_copy():
    images = torch.rand(NUM_ENVS, H, W, 3)
    out = _make()(images)
    assert torch.equal(out, images)
    out.zero_()
    assert images.max() > 0


def test_neutral_values_are_identity():
    neutral = dict(brightness=0.0, contrast=1.0, saturation=1.0, channel_gain=1.0, gamma=1.0, shift_x_px=0.0)
    neutral.update(shift_y_px=0.0, rotation_deg=0.0, scale=1.0, blur_sigma_px=0.0, noise_std=0.0)
    images = torch.rand(NUM_ENVS, H, W, 3)
    out = _make(**{name: (v, v) for name, v in neutral.items()})(images)
    torch.testing.assert_close(out, images, atol=1e-5, rtol=0)


def test_shift_direction():
    out = _make(shift_x_px=(3.0, 3.0), shift_y_px=(2.0, 2.0))(_dot(10, 8))
    torch.testing.assert_close(out, _dot(13, 10), atol=1e-5, rtol=0)


def test_rotation_clockwise_with_shift():
    # center is at pixel coordinates (15.5, 11.5): a dot right of it rotates below it, then it is shifted
    out = _make(rotation_deg=(90.0, 90.0), shift_x_px=(2.0, 2.0))(_dot(20, 12))
    torch.testing.assert_close(out, _dot(17, 16), atol=1e-4, rtol=0)


def test_scale_enlarges():
    images = torch.zeros(NUM_ENVS, H, W, 3)
    images[:, 8:16, 12:20] = 1.0
    out = _make(scale=(2.0, 2.0))(images)
    assert out.sum() == pytest.approx(4 * images.sum().item(), rel=0.05)


def test_blur_is_per_env():
    aug = _make(blur_sigma_px=(0.0, 2.0))
    aug.parameters["blur_sigma_px"][:] = torch.tensor([0.0, 0.5, 1.0, 2.0])
    out = aug(_dot(16, 12))
    peaks = out[:, 12, 16, 0]
    torch.testing.assert_close(out[0], _dot(16, 12)[0])
    assert (peaks[:-1] > peaks[1:]).all()
    torch.testing.assert_close(out.sum(dim=(1, 2, 3)), torch.full((NUM_ENVS,), 3.0))


def test_parameters_persist_and_reset_selected_envs():
    torch.manual_seed(0)
    aug = _make(brightness=(-0.2, 0.2), channel_gain=(0.8, 1.2))
    images = torch.full((NUM_ENVS, H, W, 3), 0.5)
    first = aug(images)
    assert torch.equal(first, aug(images))
    aug.reset([1, 3])
    second = aug(images)
    assert torch.equal(first[[0, 2]], second[[0, 2]])
    assert not torch.isclose(first[1], second[1]).all()
    assert not torch.isclose(first[3], second[3]).all()


def test_noise_changes_every_call():
    aug = _make(noise_std=(0.05, 0.05))
    images = torch.full((NUM_ENVS, H, W, 3), 0.5)
    assert not torch.equal(aug(images), aug(images))


@pytest.mark.parametrize("ranges", [dict(gamma=(0.0, 1.0)), dict(brightness=(1.0, 0.0)), dict(noise_std=(-1.0, 0.0))])
def test_invalid_ranges(ranges):
    with pytest.raises(ValueError):
        _make(**ranges)


def test_invalid_images():
    with pytest.raises(ValueError):
        _make()(torch.zeros(NUM_ENVS, 3, H, W))
    with pytest.raises(ValueError):
        _make()(torch.zeros(NUM_ENVS, H, W, 3, dtype=torch.uint8))
