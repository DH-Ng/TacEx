"""Contact depth maps and masks, as a detector on a real sensor would deliver them."""

from __future__ import annotations

import cv2
import math
import numpy as np
import torch
from collections.abc import Sequence
from typing import TYPE_CHECKING

from ..gelsight_simulator import GelSightSimulator

if TYPE_CHECKING:
    from ...gelsight_sensor import GelSightSensor
    from .contact_sim_cfg import ContactSimulatorCfg


class ContactSimulator(GelSightSimulator):
    """Produces ``contact_depth`` (mm, 0 outside of contacts) and ``contact_mask`` (0 or 1).

    By default they are taken from the height map and have the camera resolution. With ``cfg.surface_model_path`` they
    are estimated from the simulated ``tactile_rgb`` image by the surface reconstruction of the real sensor (package
    ``gelsight`` of gsrobotics) and have the tactile image resolution. The backgrounds are the ones of the optical
    simulator.

    Randomization, noise and dropout only affect these outputs; the height map and the indentation depth stay as they
    are.

    Debug visualization: turn on the USD attribute ``debug_contact_depth`` or ``debug_contact_mask`` of a sensor prim to
    see the output as a grayscale image (depth: white = ``cfg.debug_vis_max_depth_mm`` or deeper).
    """

    cfg: ContactSimulatorCfg

    RANDOMIZABLE = dict.fromkeys(
        ("gel_offset_mm", "threshold_mm", "gain", "shift_x_px", "shift_y_px", "rotation_deg", "scale"), "uniform"
    )

    def __init__(self, sensor: GelSightSensor, cfg: ContactSimulatorCfg):
        super().__init__(sensor=sensor, cfg=cfg)
        # (data_type, env id) -> (window, image provider)
        self._debug_windows = {}

    def _initialize_impl(self):
        self._num_envs = self.sensor._num_envs
        self._init_randomization(self._num_envs)
        self._reconstruction = None
        """Surface reconstruction of gsrobotics, if a surface model is used."""
        if self.cfg.surface_model_path is not None:
            if "gel_offset_mm" in self.randomized_parameters:
                raise ValueError("The randomization of 'gel_offset_mm' is not supported with surface_model_path.")
            self._init_surface_model()

    def _init_surface_model(self):
        if "tactile_rgb" not in self.sensor.cfg.data_types or self.sensor.optical_simulator is None:
            raise ValueError("surface_model_path requires an optical simulator and 'tactile_rgb' in data_types.")
        try:
            from gelsight.utilities.reconstruction import Reconstruction3D
        except ImportError as error:
            raise ImportError(
                "surface_model_path requires the `gelsight` package of gsrobotics (pip install -e <gsrobotics>)."
            ) from error
        height, width = self.sensor.optical_simulator.get_output_shape("tactile_rgb")[:2]
        camera_cfg = self.sensor.cfg.sensor_camera_cfg
        self._reconstruction = Reconstruction3D(
            width,
            height,
            use_gpu=str(self._device).startswith("cuda"),
            net_path=self.cfg.surface_model_path,
            mm_per_pixel=camera_cfg.mm_per_pixel * camera_cfg.reference_img_res[0] / width,
        )
        # the backgrounds of the optical simulator (initialized before) and the gradients predicted for them
        images = self._reconstruction_input(self.sensor.optical_simulator.no_contact_images()[0])
        batches = [
            self._reconstruction.prepare_backgrounds(batch) for batch in images.split(self.cfg.surface_batch_size)
        ]
        self._backgrounds, self._background_gradients = (torch.cat(tensors) for tensors in zip(*batches, strict=True))

    def get_output_shape(self, data_type: str) -> tuple[int, ...]:
        if data_type not in ("contact_depth", "contact_mask"):
            return super().get_output_shape(data_type)
        if self._reconstruction is not None:
            return self._reconstruction.image_shape[:2]
        width, height = self.sensor.camera_resolution
        return (height, width)

    def _parameter(self, name: str, default: float) -> torch.Tensor:
        """Values (num_envs,) of a randomizable parameter."""
        values = self.randomized_parameters.get(name)
        return torch.full((self._num_envs,), default, device=self._device) if values is None else values

    def _reconstruction_input(self, images: torch.Tensor) -> torch.Tensor:
        """``tactile_rgb`` images (..., 3) as BGR images in 8 bit levels, the input of the surface reconstruction."""
        return (images.clamp(0.0, 1.0) * 255).round().flip(-1).to(self._reconstruction.device)

    def _estimate_contacts(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Contact depths and masks (N, H, W) estimated from the tactile images, in batches of envs."""
        thresholds = self._parameter("threshold_mm", self.cfg.threshold_mm).to(self._reconstruction.device)
        images = self.sensor._data.output["tactile_rgb"]
        index = self.sensor.optical_simulator.no_contact_images()[1].to(self._reconstruction.device)
        outputs = []
        for start in range(0, self._num_envs, self.cfg.surface_batch_size):
            batch = slice(start, start + self.cfg.surface_batch_size)
            outputs.append(
                self._reconstruction.get_contact_outputs_batch(
                    self._reconstruction_input(images[batch]),
                    self._backgrounds[index[batch]],
                    self._background_gradients[index[batch]],
                    thresholds[batch],
                )
            )
        depth, mask = (
            torch.cat([out[key] for out in outputs]).to(self._device) for key in ("contact_depth", "contact_mask")
        )
        return depth, mask

    def contact_simulation(self):
        transform = any(
            name in self.randomized_parameters for name in ("shift_x_px", "shift_y_px", "rotation_deg", "scale")
        )
        if self._reconstruction is None:
            height = self.sensor._data.output["height_map"].to(self._device)
            offset = self._parameter("gel_offset_mm", 0.0)[:, None, None]
            # the height map is 0 where there is nothing beyond the nominal gel surface: no offset there
            depth = torch.where(height < 0, offset - height, 0.0).clamp(min=0.0)
            if transform:
                depth = self._transform(depth)
            contact = depth > self._parameter("threshold_mm", self.cfg.threshold_mm)[:, None, None]
        else:
            depth, mask = self._estimate_contacts()
            if transform:
                depth, mask = self._transform(depth), self._transform(mask)
            contact = mask > 0.5
        if self.cfg.dropout_prob > 0:
            contact &= (torch.rand(self._num_envs, device=self._device) >= self.cfg.dropout_prob)[:, None, None]

        out = self._output_buffers.get("contact_mask")
        if out is not None:
            out[:] = contact.to(out.device)
        out = self._output_buffers.get("contact_depth")
        if out is not None:
            depth = depth * self._parameter("gain", 1.0)[:, None, None]
            if self.cfg.noise_std_mm > 0:
                depth = depth + self.cfg.noise_std_mm * torch.randn_like(depth)
            out[:] = (depth.clamp(min=0.0) * contact).to(out.device)

    def _transform(self, depth: torch.Tensor) -> torch.Tensor:
        """Shifts, rotates and zooms the maps (N, H, W) (bilinear, zeros outside)."""
        n, h, w = depth.shape
        angle = self._parameter("rotation_deg", 0.0) * (math.pi / 180.0)
        scale = self._parameter("scale", 1.0)
        cos, sin = torch.cos(angle) / scale, torch.sin(angle) / scale
        shift_x = 2.0 * self._parameter("shift_x_px", 0.0) / w
        shift_y = 2.0 * self._parameter("shift_y_px", 0.0) / h
        # affine_grid works in normalized coordinates: correct for the aspect ratio
        theta = torch.stack([cos, -sin * h / w, shift_x, sin * w / h, cos, shift_y], dim=-1).view(n, 2, 3)
        grid = torch.nn.functional.affine_grid(theta, [n, 1, h, w], align_corners=False)
        return torch.nn.functional.grid_sample(depth[:, None], grid, align_corners=False)[:, 0]

    def reset(self, env_ids: Sequence[int] | None = None):
        """Draws new parameters and writes "no contact" into the env_ids rows of the outputs."""
        self.randomize(env_ids)
        for out in self._output_buffers.values():
            index = slice(None) if env_ids is None else torch.as_tensor(env_ids, device=out.device)
            out[index] = 0.0

    def _set_debug_vis_impl(self, debug_vis: bool):
        if not debug_vis:
            for window, provider in self._debug_windows.values():
                window.destroy()
                provider.destroy()
            self._debug_windows = {}

    def _debug_vis_callback(self, event):
        if self.sensor.prim_view is None:
            return
        import omni.ui

        max_values = {"contact_depth": self.cfg.debug_vis_max_depth_mm, "contact_mask": 1.0}
        for i, prim in enumerate(self.sensor.prim_view.prims):
            for data_type in self._output_buffers:
                key = (data_type, i)
                attr = prim.GetAttribute(f"debug_{data_type}")
                if attr and attr.Get():
                    # the sensor's output, i.e. including latency
                    image = self.sensor._data.output[data_type][i] / max_values[data_type]
                    gray = (image.clamp(0.0, 1.0) * 255).to(torch.uint8).cpu().numpy()
                    frame = cv2.cvtColor(np.ascontiguousarray(gray), cv2.COLOR_GRAY2RGBA)
                    height, width = gray.shape
                    if key not in self._debug_windows:
                        window = omni.ui.Window(
                            f"{self.sensor.prim_view.prim_paths[i]}/{data_type}", width=width, height=height
                        )
                        self._debug_windows[key] = (window, omni.ui.ByteImageProvider())
                    window, provider = self._debug_windows[key]
                    with window.frame:
                        provider.set_bytes_data(frame.flatten().data, [width, height])
                        omni.ui.ImageWithProvider(provider)
                elif key in self._debug_windows:
                    window, provider = self._debug_windows.pop(key)
                    window.destroy()
                    provider.destroy()
