# SPDX-License-Identifier: GPL-3.0-only
"""Undeformed gel shapes: builds a Taxim calibration folder with another ``gelmap.npy``."""

from __future__ import annotations

import json
import numpy as np
from pathlib import Path

PROCEDURAL_SHAPES = ["flat", "dome", "cylinder_x", "cylinder_y", "tilt", "wave"]


def gel_height(shape: str, amplitude_mm: float, resolution: tuple[int, int]) -> np.ndarray:
    """Gel height (rows, cols) in mm for a procedural shape: 0 at the highest point, ``-amplitude_mm`` at the lowest."""
    rows, cols = resolution
    x, y = np.meshgrid(np.linspace(-1, 1, cols), np.linspace(-1, 1, rows))
    profiles = {
        "flat": lambda: np.zeros_like(x),
        "dome": lambda: (x**2 + y**2) / 2.0,
        "cylinder_x": lambda: x**2,  # curved along x
        "cylinder_y": lambda: y**2,
        "tilt": lambda: (x + 1.0) / 2.0,
        "wave": lambda: (1.0 - np.cos(2.0 * np.pi * x)) / 2.0,
    }
    return -amplitude_mm * profiles[shape]()


def make_calib_folder(calib_dir: str, gel_shape: str, amplitude_mm: float, out_dir: str) -> str:
    """Calibration folder for the requested gel shape.

    Args:
        calib_dir: Taxim calibration folder to start from.
        gel_shape: ``"calib"`` (keep its gel map), one of ``PROCEDURAL_SHAPES`` or the path of a ``.npy`` file in
            the format of Taxim's ``gelmap.npy`` (heights in calibration pixels, larger = farther from the camera).
        amplitude_mm: Height range of the procedural shapes.
        out_dir: Empty directory in which a new calibration folder is assembled.

    Returns:
        The folder to pass to Taxim (``calib_dir`` itself for ``"calib"``).
    """
    if gel_shape == "calib":
        return calib_dir
    source, target = Path(calib_dir).resolve(), Path(out_dir)
    sensor = json.loads((source / "params.json").read_text())["sensor"]
    resolution = (sensor["h"], sensor["w"])
    if gel_shape in PROCEDURAL_SHAPES:
        gel_map = gel_height(gel_shape, amplitude_mm, resolution) / sensor["pixmm"]
    elif gel_shape.endswith(".npy"):
        gel_map = np.load(gel_shape)
        if gel_map.shape != resolution:
            raise ValueError(f"Gel map {gel_shape} has shape {gel_map.shape}, expected {resolution}.")
    else:
        raise ValueError(f"Unknown gel shape '{gel_shape}': use calib, {PROCEDURAL_SHAPES} or a .npy file.")
    for file in source.iterdir():
        if file.name != "gelmap.npy":
            (target / file.name).symlink_to(file)
    np.save(target / "gelmap.npy", gel_map.astype(np.float32))
    return str(target)
