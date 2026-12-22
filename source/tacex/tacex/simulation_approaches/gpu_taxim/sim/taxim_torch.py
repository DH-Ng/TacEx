from __future__ import annotations

import math
import numpy as np
import torch
import warnings
from collections.abc import Sequence
from functools import lru_cache
from pathlib import Path
from torch.nn.functional import conv2d
from typing import Any

from torchvision.transforms import InterpolationMode
from torchvision.transforms.functional import resize

from .calibration import CALIB_GELSIGHT
from .stretched_sheet import stretched_sheet
from .taxim_impl import ArrayType, TaximImpl


@torch.jit.script
def fast_conv2d(input: torch.Tensor, kernel: torch.Tensor) -> torch.Tensor:
    """
    Uses Fast-Fourier-Transformation to compute a 2D convolution efficiently. The speed-up is more significant for
    larger kernel sizes.
    :param input:  A (..., C, H, W) tensor containing the 2D data to compute the convolution for.
    :param kernel: A (KH, KW) tensor containing the kernel.
    :return: A (..., C, H, W) tensor containing the result.
    """
    assert all(e % 2 == 1 for e in kernel.shape[-2:])
    input_padded = input

    kpy = input_padded.shape[-2] - kernel.shape[-2]
    kpx = input_padded.shape[-1] - kernel.shape[-1]
    kernel_pad_size = (0, kpx, 0, kpy)
    kernel_padded = torch.nn.functional.pad(kernel, kernel_pad_size, mode="constant", value=0.0)

    # the data is real: half of the spectrum is enough
    input_ft = torch.fft.rfft2(input_padded)
    kernel_ft = torch.fft.rfft2(kernel_padded[None])
    output_ft = input_ft * torch.conj(kernel_ft)
    output = torch.fft.irfft2(output_ft, s=(input.shape[-2], input.shape[-1]))[
        ...,
        : input.shape[-2] - (kernel.shape[-2] - 1),
        : input.shape[-1] - (kernel.shape[-1] - 1),
    ]
    return output


class TaximTorch(torch.nn.Module, TaximImpl[torch.Tensor, torch.device]):
    __constants__ = ["_device", "_shadow_depth_0", "_gel_map_shift"]

    def __init__(
        self,
        calib_folder: Path = CALIB_GELSIGHT,
        params: dict[str, dict[str, Any]] | None = None,
        device: torch.device | str = "cpu",
    ):
        """

        :param device:       Torch device on which the computation should run.
        :param calib_folder: Path to the folder with the calibration files.
        :param params:       Simulator parameters. Values set in this dictionary override values set in params.json
                             in the calib_folder.
        """
        with torch.no_grad():
            torch.nn.Module.__init__(self)
            TaximImpl.__init__(
                self,
                "torch",
                torch.device(device),
                calib_folder=calib_folder,
                params=params,
            )

            # Polynomial calibration file
            data = np.load(str(calib_folder / "polycalib.npz"))
            # The order of RGB in the data got mixed up: grad_b and grad_r are switched
            poly_grad = (
                torch.from_numpy(np.stack([data["grad_b"], data["grad_g"], data["grad_r"]], axis=0) / 255)
                .float()
                .to(device)
            )
            # Intensity change relative to the flat gel (channel, magnitude, direction, feature): a flat gel renders
            # exactly the background image. At zero slope the direction is meaningless, hence the mean over directions
            # as reference and an all zero first magnitude bin.
            self.__poly_grad = poly_grad - poly_grad[:, 0].mean(dim=1)[:, None, None]
            self.__poly_grad[:, 0] = 0.0

            gel_map = self.__np_img_to_torch(np.load(str(calib_folder / "gelmap.npy")), has_channels=False)
            gel_map = (
                self.__gaussian_blur(gel_map, self.sim_params.deform_final_sigma(gel_map.shape[1:]))[0]
                * self.sensor_params.gelmap_pixmm
            )

            # Normalize gel map to have a maximum of 0
            self.__gel_map_shift = gel_map.max().item()
            self.__gel_map_full_res = gel_map - self.__gel_map_shift

            data_file = np.load(str(calib_folder / "dataPack.npz"), allow_pickle=True)
            f0 = self.__bgr_to_rgb(self.__np_img_to_torch(data_file["f0"] / 255))
            # processed calibration background, the intensity changes of the polynomial table are relative to its sensor
            self.__bg_cal = self.__process_initial_frame(f0)
            # custom background (3xHxW or Nx3xHxW), None means the calibration background is used
            self.__bg_custom: torch.Tensor | None = None
            self.__bg_mode = "multiplicative"
            # (background, gain) per render shape
            self.__bg_cache: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor | None]] = {}
            # contact-free intensity changes of a curved gel per render shape
            self.__rest_intensity_cache: dict[tuple[int, int], torch.Tensor | None] = {}

            # Shadow calibration
            self.__shadow_depth_0 = 0.4
            shadow_data = np.load(str(calib_folder / "shadowTable.npz"), allow_pickle=True)
            direction = torch.from_numpy(shadow_data["shadowDirections"]).float().to(device)

            # use a fan of angles around the direction
            fan_angle = self.sim_params.fan_angle
            num_fan_rays = int(fan_angle * 2 / self.sim_params.fan_precision)
            self.__shadow_direction_fan_angles = direction.unsqueeze(-1) + torch.linspace(
                -fan_angle, fan_angle, num_fan_rays, device=device
            )

            shadow_table = shadow_data["shadowTable"]
            # Append an extra empty entry for heights outside the range
            # Flipping here to transform BGR format to RGB
            shadow_table = np.concatenate(
                [
                    np.flip(shadow_table, axis=0),
                    [[[]] * shadow_table.shape[1]] * shadow_table.shape[0],
                ],
                axis=2,
            )
            max_shadow_table_len = max(map(len, shadow_table.reshape((-1,))))
            self.__shadow_table_padded = (
                torch.tensor(
                    [e + [np.inf] * (max_shadow_table_len - len(e)) for e in shadow_table.reshape((-1,))],
                    device=device,
                    dtype=torch.float,
                ).reshape(shadow_table.shape + (-1,))
                / 255
            )
            # number of steps of each shadow ray (direction, height), i.e. of the longest channel
            self.__shadow_ray_length = torch.isfinite(self.__shadow_table_padded).sum(-1).amax(0)

            self.__get_gel_map_cached = lru_cache(self.__get_gel_map)
            self.__get_precomputed_features_cached = lru_cache(self.__get_precomputed_features)

    @property
    def background_img(self) -> torch.Tensor:
        """The 3xHxW background image. With per-env backgrounds, the one of the first env."""
        bg = self.__get_background((self.height, self.width))[0]
        return bg[0] if bg.dim() == 4 else bg

    def set_background(
        self,
        img: torch.Tensor | None,
        mode: str = "multiplicative",
        env_ids: Sequence[int] | torch.Tensor | None = None,
        process: bool = True,
    ):
        """
        Replaces the background image, i.e. the image of the sensor without contact.

        :param img:     RGB image(s) with values in [0, 1] of shape 3xHxW (shared by all height maps) or Nx3xHxW (one
                        per height map of a batch of size N). `None` restores the calibration background.
        :param mode:    How the intensity changes caused by contact are combined with the background.
                        "multiplicative" scales them with the brightness of the new background relative to the
                        calibration background (per pixel and channel). "additive" adds them unchanged.
        :param env_ids: If given, only these entries of the current Nx3xHxW backgrounds are replaced. `img` then has
                        the shape len(env_ids)x3xHxW and the same HxW as the current backgrounds.
        :param process: Whether to apply the same preprocessing as for the calibration frame.
        """
        if mode not in ("multiplicative", "additive"):
            raise ValueError(f"Unknown background mode: {mode}")
        if img is None:
            if env_ids is not None:
                raise ValueError("env_ids requires an image.")
            self.__bg_custom = None
        else:
            if img.dim() not in (3, 4) or img.shape[-3] != 3:
                raise ValueError(f"Expected a 3xHxW or Nx3xHxW image, got {tuple(img.shape)}.")
            img = img.to(self.device).float()
            if process:
                with torch.no_grad():
                    if img.dim() == 3:
                        img = self.__process_initial_frame(img)
                    else:
                        img = torch.stack([self.__process_initial_frame(e) for e in img])
            if env_ids is None:
                self.__bg_custom = img.clone()
            else:
                if self.__bg_custom is None or self.__bg_custom.dim() != 4 or mode != self.__bg_mode:
                    raise ValueError("env_ids requires per-env backgrounds with the same mode to be set already.")
                self.__bg_custom[env_ids] = img
        self.__bg_mode = mode
        self.__bg_cache.clear()

    def __get_background(self, shape: tuple[int, int]) -> tuple[torch.Tensor, torch.Tensor | None]:
        """
        :return: The background at the given shape and the factor for the contact intensity changes (None means 1).
        """
        if shape not in self.__bg_cache:
            bg_cal = resize(self.__bg_cal, list(shape), interpolation=InterpolationMode.BILINEAR)
            bg, gain = bg_cal, None
            if self.__bg_custom is not None:
                bg = resize(self.__bg_custom, list(shape), interpolation=InterpolationMode.BILINEAR)
                if self.__bg_mode == "multiplicative":
                    # the lower bound avoids amplifying noise where the calibration background is nearly black
                    gain = bg / torch.clip(bg_cal, min=0.05)
            self.__bg_cache[shape] = (bg, gain)
        return self.__bg_cache[shape]

    def __composite(self, delta: torch.Tensor) -> torch.Tensor:
        """
        Combines the contact intensity changes (Bx3xHxW) with the background.
        """
        bg, gain = self.__get_background((delta.shape[-2], delta.shape[-1]))
        if bg.dim() == 4 and bg.shape[0] != delta.shape[0]:
            raise ValueError(f"Got {bg.shape[0]} backgrounds for a batch of {delta.shape[0]} height maps.")
        if gain is not None:
            delta = delta * gain
        return delta + bg

    def __get_precomputed_features(self, shape: tuple[int, int]) -> torch.Tensor:
        yy, xx = torch.meshgrid(
            torch.linspace(0, self.height, shape[0] + 1, device=self.device)[:-1],
            torch.linspace(0, self.width, shape[1] + 1, device=self.device)[:-1],
            indexing="ij",
        )
        xf = xx.flatten()
        yf = yy.flatten()
        return torch.stack(
            [
                xf * xf,
                yf * yf,
                xf * yf,
                xf,
                yf,
                torch.ones(shape[0] * shape[1], device=self.device),
            ],
            dim=-1,
        )

    def __get_gel_map(self, shape: tuple[int, int]) -> torch.Tensor:
        return resize(
            self.__gel_map_full_res[None],
            list(shape),
            interpolation=InterpolationMode.BILINEAR,
        )[0]

    def convert_height_map(self, height_map: np.ndarray) -> ArrayType:
        return torch.from_numpy(height_map).to(self.device).float()

    def img_to_numpy(self, img: ArrayType) -> np.ndarray:
        b_dims = len(img.shape[:-3])
        return img.permute(*range(b_dims), -2, -1, -3).cpu().numpy()

    @torch.jit.export
    def _render_impl(
        self,
        height_map: ArrayType,
        with_shadow: bool = True,
        press_depth: float | None = None,
        orig_hm_fmt: bool = False,
        deformation: dict[str, torch.Tensor] | None = None,
    ) -> ArrayType:
        with torch.no_grad():
            batch_shape = height_map.shape[:-2]
            height_map = height_map.reshape((-1,) + height_map.shape[-2:])

            if orig_hm_fmt:
                height_map = self.__gel_map_shift - height_map

            if press_depth is not None:
                height_map = self.__get_shifted_height_map(press_depth, height_map)

            if deformation is not None:
                self.__check_deformation(deformation, height_map.shape[0])

            # simulate tactile images
            sim_img = self.__render(height_map, shadow=with_shadow, deformation=deformation)

            sim_img = sim_img.reshape(batch_shape + sim_img.shape[-3:])
            return sim_img

    @torch.jit.ignore
    def render(
        self,
        height_map: torch.Tensor,
        with_shadow: bool = True,
        press_depth: float | None = None,
        orig_hm_fmt: bool = False,
    ) -> torch.Tensor:
        return super().render(height_map, with_shadow, press_depth, orig_hm_fmt)

    def forward(
        self,
        height_map: torch.Tensor,
        with_shadow: bool = False,
        press_depth: float | None = None,
        orig_hm_fmt: bool = False,
    ) -> torch.Tensor:
        return self.render(height_map, with_shadow, press_depth, orig_hm_fmt)

    def __bgr_to_rgb(self, img: torch.Tensor) -> torch.Tensor:
        """
        Transforms an image from BGR to RGB.
        :param img: Image to transform. Assumed to have shape (..., 3, H, W), where H and W are the height and width of
                    the image.
        :return: Transformed image
        """
        return torch.flip(img, dims=(-3,))

    def __polynomial_intensity(self, grad_mag: torch.Tensor, grad_dir: torch.Tensor) -> torch.Tensor:
        """
        Intensity changes (Bx3xHxW) relative to a flat gel for the given surface gradients (BxHxW).
        """
        shape = (grad_mag.shape[-2], grad_mag.shape[-1])
        height, width = shape

        # discretize grids
        x_binr = 0.5 * torch.pi / (self.sensor_params.num_bins - 1)  # x [0,pi/2]
        y_binr = 2 * torch.pi / (self.sensor_params.num_bins - 1)  # y [-pi, pi]

        # look up polynomial table and assign intensity, interpolating between neighboring bins
        num_bins = self.sensor_params.num_bins
        pos_mag = torch.clip(grad_mag / x_binr, 0, num_bins - 1)
        pos_dir = (grad_dir + torch.pi) / y_binr
        low_mag, low_dir = torch.floor(pos_mag), torch.floor(pos_dir)
        frac_mag, frac_dir = pos_mag - low_mag, pos_dir - low_dir

        features = self.__get_precomputed_features_cached(shape).unsqueeze(0)
        sim_img_flat = 0.0
        for off_mag, weight_mag in ((0, 1 - frac_mag), (1, frac_mag)):
            idx_mag = torch.clip(low_mag.long() + off_mag, max=num_bins - 1)
            for off_dir, weight_dir in ((0, 1 - frac_dir), (1, frac_dir)):
                # the first and last direction bin are the same angle
                idx_dir = (low_dir.long() + off_dir) % (num_bins - 1)
                params = self.__poly_grad[:, idx_mag, idx_dir].transpose(0, 1)
                intensity = (features * torch.flatten(params, start_dim=-3, end_dim=-2)).sum(-1)
                sim_img_flat = sim_img_flat + torch.flatten(weight_mag * weight_dir, -2).unsqueeze(1) * intensity
        sim_img_r = torch.unflatten(sim_img_flat, dim=-1, sizes=(height, width))
        return sim_img_r

    def __check_deformation(self, deformation: dict[str, torch.Tensor], num_images: int):
        sheet = self.sim_params.deform_model == "sheet"
        allowed = {"sheet_length_mm"} if sheet else {"contact_scale", "blur_scale"}
        for name, values in deformation.items():
            if name not in allowed:
                raise ValueError(
                    f"Unknown per image parameter '{name}' of deform_model '{self.sim_params.deform_model}',"
                    f" use {sorted(allowed)}."
                )
            if values.shape != (num_images,):
                raise ValueError(f"'{name}' needs one value per image ({num_images}), got {tuple(values.shape)}.")

    def __get_rest_intensity(
        self, shape: tuple[int, int], deformation: dict[str, torch.Tensor] | None = None
    ) -> torch.Tensor | None:
        """
        Intensity changes (1x3xHxW) of the undeformed gel. They are already part of the background image, hence they are
        subtracted from the simulated intensity changes. `None` for a flat gel, where they are zero.
        """
        if deformation is not None:
            gel_map = self.__get_gel_map_cached(shape)
            if gel_map.max() - gel_map.min() > 1e-4:
                # the deformation of a curved gel depends on the parameters: not cacheable
                num_images = len(next(iter(deformation.values())))
                return self.__compute_rest_intensity(shape, num_images, deformation)
        if shape not in self.__rest_intensity_cache:
            intensity = None
            gel_map = self.__get_gel_map_cached(shape)
            if gel_map.max() - gel_map.min() > 1e-4:  # in mm
                intensity = self.__compute_rest_intensity(shape, 1, None)
            self.__rest_intensity_cache[shape] = intensity
        return self.__rest_intensity_cache[shape]

    def __compute_rest_intensity(
        self, shape: tuple[int, int], num_images: int, deformation: dict[str, torch.Tensor] | None
    ) -> torch.Tensor:
        flat_height_map = torch.zeros((num_images,) + shape, device=self.device)
        deformed_gel, _ = self.__compute_gel_pad_deformation(flat_height_map, deformation)
        grad_mag, grad_dir = self.__generate_normals(-deformed_gel / self.sensor_params.pixmm)
        return self.__polynomial_intensity(grad_mag, grad_dir)

    def __render(
        self, height_map: torch.Tensor, shadow: bool = False, deformation: dict[str, torch.Tensor] | None = None
    ) -> torch.Tensor:
        """
        Simulates the tactile image from the height map.
        :param height_map: Height map to generate tactile image for in mm.
        :param shadow:     Whether to generate shadows.
        :return: A 3xHxW torch tensor containing the resulting image in RGB format.
        """
        shape = height_map.shape[1:]
        height, width = shape

        deformed_gel, contact_mask = self.__compute_gel_pad_deformation(height_map, deformation)

        # generate gradients of the height map
        deformed_gel_px = deformed_gel / self.sensor_params.pixmm
        grad_mag, grad_dir = self.__generate_normals(-deformed_gel_px)

        # raw simulated image without background: intensity changes relative to the undeformed gel
        sim_img_r = self.__polynomial_intensity(grad_mag, grad_dir)
        rest_intensity = self.__get_rest_intensity(shape, deformation)
        if rest_intensity is not None:
            sim_img_r = sim_img_r - rest_intensity

        if not shadow:
            # Add background to simulated image
            sim_img = self.__composite(sim_img_r)
            return torch.clip(sim_img, 0, 1)

        # find shadow attachment area
        kernel_size_float = np.array(self.sim_params.shadow_attachment_kernel_size(shape))
        kernel_size_float_total = np.round(kernel_size_float * 2).astype(np.int_)
        first_round = kernel_size_float_total // 2
        rounds = [first_round, kernel_size_float_total - first_round]
        dilated_mask = contact_mask[..., None, :, :].float()
        for ks in rounds:
            kernel = torch.ones((1, 1, *np.flip(np.maximum(1, ks))), device=self.device)
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", category=UserWarning)
                dilated_mask = conv2d(dilated_mask, kernel, padding="same")
        enlarged_mask = dilated_mask[..., 0, :, :] != 0
        boundary_contact_mask = enlarged_mask & ~contact_mask

        batch_idx, y_coord, x_coord = torch.where(boundary_contact_mask)

        # position in the shadow table, between the bins of direction and height
        norm_pos = (grad_dir[batch_idx, y_coord, x_coord] + np.pi) / self.sim_params.discretize_precision
        norm_low = torch.floor(norm_pos).long()
        contact_map = (self.__get_gel_map_cached(shape) - deformed_gel)[batch_idx, y_coord, x_coord]
        height_pos = (contact_map - self.__shadow_depth_0) / self.sim_params.height_precision + 6
        height_low = torch.floor(height_pos).long()
        max_height_idx = self.__shadow_table_padded.shape[2] - 1
        corners = []
        for off_n, weight_n in ((0, 1 - (norm_pos - norm_low)), (1, norm_pos - norm_low)):
            n_idx = (norm_low + off_n) % self.__shadow_table_padded.shape[1]
            for off_h, weight_h in ((0, 1 - (height_pos - height_low)), (1, height_pos - height_low)):
                h_idx = height_low + off_h
                h_idx = torch.where((h_idx < 0) | (h_idx >= max_height_idx), max_height_idx, h_idx)
                corners.append((n_idx, h_idx, weight_n * weight_h))

        ray_length = torch.stack([self.__shadow_ray_length[n, h] for n, h, _ in corners]).amax(0)
        pixel = torch.repeat_interleave(ray_length)
        step = torch.arange(pixel.shape[0], device=self.device) - (torch.cumsum(ray_length, 0) - ray_length)[pixel]

        # (x,y) coordinates of all pixels to attach shadow, shape (entries, fan rays)
        shadow_step = self.sim_params.shadow_step(shape)
        offset = (norm_pos - norm_low) * self.sim_params.discretize_precision
        thetas = self.__shadow_direction_fan_angles[norm_low[pixel]] + offset[pixel].unsqueeze(-1)
        x_start = x_coord[pixel].unsqueeze(-1)
        y_start = y_coord[pixel].unsqueeze(-1)
        distance = (step + 1).unsqueeze(-1)
        shadow_coords_x = (x_start + shadow_step[1] * distance * torch.cos(thetas)).long()
        shadow_coords_y = (y_start + shadow_step[0] * distance * torch.sin(thetas)).long()
        batch_offset = batch_idx[pixel].unsqueeze(-1) * (width * height)
        start_flat = batch_offset + y_start * width + x_start
        target_flat = (
            batch_offset
            + torch.clip(shadow_coords_y, 0, height - 1) * width
            + torch.clip(shadow_coords_x, 0, width - 1)
        )
        sc_valid = (
            (shadow_coords_x >= 0)
            & (shadow_coords_x < width)
            & (shadow_coords_y >= 0)
            & (shadow_coords_y < height)
            & (deformed_gel_px.flatten()[start_flat] < deformed_gel_px.flatten()[target_flat])
        )

        # invalid entries write inf, which changes nothing: no data dependent shapes needed
        # a ray which has ended counts as no intensity change; inf where all four have
        values, any_value = 0.0, False
        for n_idx, h_idx, weight in corners:
            corner = self.__shadow_table_padded[:, n_idx[pixel], h_idx[pixel], step]
            present = torch.isfinite(corner)
            values = values + weight[pixel] * torch.where(present, corner, 0.0)
            any_value = any_value | present
        values = torch.where(any_value, values, np.inf)
        values = torch.where(sc_valid, values.unsqueeze(-1), np.inf).flatten(1)
        index = torch.where(sc_valid, target_flat, 0).flatten()
        bs = sim_img_r.shape[0]
        shadow_img_flat = torch.full((sim_img_r.shape[1], bs * width * height), np.inf, device=self.device)
        # per pixel, keep the darkest of all shadow values which fall onto it (inf where there is none)
        shadow_img_flat.scatter_reduce_(dim=1, index=index.expand_as(values), src=values, reduce="amin")
        shadow_img = torch.reshape(shadow_img_flat, (sim_img_r.shape[1], bs, height, width)).transpose(0, 1)
        sim_img_r = torch.minimum(sim_img_r, shadow_img)

        # only the intensity changes are blurred, the background stays as sharp as without shadows
        shadow_sim = self.__gaussian_blur(sim_img_r, self.sim_params.shadow_blur_sigma(shape))
        shadow_sim = self.__gaussian_blur(shadow_sim, self.sim_params.deform_final_sigma(shape))

        return torch.clip(self.__composite(shadow_sim), 0, 1)

    def __np_img_to_torch(self, img: np.ndarray, has_channels: bool = True) -> torch.Tensor:
        """
        Converts a numpy image to torch.
        :param img: Image to convert.
        :param has_channels: Whether the image has a channel dimension.
        :return: Torch tensor containing the image.
        """
        img_torch = torch.from_numpy(img).to(self.device).float()
        if has_channels:
            b_dims = len(img_torch.shape[:-3])
            return img_torch.permute(*range(b_dims), -1, -3, -2)
        else:
            return img_torch[..., None, :, :]

    @classmethod
    def __get_gaussian_kernel1d(cls, sigma: float, kernel_size: int) -> torch.Tensor:
        x = torch.linspace(-(kernel_size - 1) * 0.5, (kernel_size - 1) * 0.5, steps=kernel_size)
        pdf = torch.exp(-0.5 * (x / sigma).pow(2))
        return pdf / pdf.sum()

    @classmethod
    def __get_gaussian_kernel2d(
        cls,
        sigma: list[float],
        kernel_size: list[int],
        dtype: torch.dtype,
        device: torch.device,
    ) -> torch.Tensor:
        kernel1d_x = cls.__get_gaussian_kernel1d(sigma[0], kernel_size[0]).to(device, dtype=dtype)
        kernel1d_y = cls.__get_gaussian_kernel1d(sigma[1], kernel_size[1]).to(device, dtype=dtype)
        kernel2d = torch.mm(kernel1d_y[:, None], kernel1d_x[None, :])
        return kernel2d

    @classmethod
    def __gaussian_blur(
        cls,
        img: torch.Tensor,
        sigma: float,
        kernel_size: int | None = None,
    ) -> torch.Tensor:
        """
        Apply Gaussian blur to the given image.
        :param img:         A 3xHxW torch tensor containing the image.
        :param sigma:       Standard deviation used for the blurring.
        :param kernel_size: Kernel size used for the blurring. If not given, it is computed such that the weight of the
                            outermost pixel is less than 1e-5.
        :return: A 3xHxW torch tensor containing the blurred image.
        """
        if kernel_size is None:
            eps = 1e-5
            sigma_np = np.array(sigma)
            # Ensure kernel size is odd
            kernel_size = (
                np.round(np.sqrt(-2 * np.log(eps * np.sqrt(2 * np.pi) * sigma_np)) * sigma_np).astype(np.int_) // 2 * 2
                + 1
            ).tolist()
        kernel = cls.__get_gaussian_kernel2d(
            sigma,
            kernel_size,
            dtype=torch.float,
            device=img.device,
        )
        p = (np.array(kernel_size) - 1) // 2
        img_padded = torch.nn.functional.pad(img, (p[0], p[0], p[1], p[1]), mode="reflect")
        return fast_conv2d(img_padded, kernel)

    @classmethod
    def __gaussian_blur_per_image(cls, img: torch.Tensor, sigma_x: torch.Tensor, sigma_y: torch.Tensor) -> torch.Tensor:
        """
        Apply a Gaussian blur of its own width to every image.
        :param img:     A NxHxW torch tensor containing the images.
        :param sigma_x: (N,) standard deviations along the width.
        :param sigma_y: (N,) standard deviations along the height.
        :return: A NxHxW torch tensor containing the blurred images.
        """
        eps = 1e-5
        kernels = []
        for sigma in (sigma_x, sigma_y):
            sigma = sigma.to(img.device, torch.float64)
            # every image keeps the kernel size which __gaussian_blur would choose for it, padded to a common one
            extent = torch.sqrt(-2 * torch.log(eps * math.sqrt(2 * math.pi) * sigma)) * sigma
            radius = torch.round(extent).long() // 2
            largest = int(radius.max())
            x = torch.arange(-largest, largest + 1, device=img.device)
            pdf = torch.exp(-0.5 * (x / sigma[:, None]).pow(2)) * (x.abs() <= radius[:, None])
            kernels.append((pdf / pdf.sum(dim=1, keepdim=True)).float())
        kernel = kernels[1][:, :, None] * kernels[0][:, None, :]
        pad_x, pad_y = (kernel.shape[2] - 1) // 2, (kernel.shape[1] - 1) // 2
        img_padded = torch.nn.functional.pad(img.unsqueeze(0), (pad_x, pad_x, pad_y, pad_y), mode="reflect")
        return fast_conv2d(img_padded, kernel)[0]

    def __process_initial_frame(self, f0: torch.Tensor):
        """
        Conduct some preprocessing on the initial frame.
        :param f0: A 3xHxW torch tensor containing the initial frame.
        :return: A 3xHxW torch tensor containing the processed initial frame.
        """
        # gaussian filtering with square kernel
        f0_blurred = self.__gaussian_blur(f0, self.sim_params.initial_frame_sigma(f0.shape[1:]))
        # Checking the difference between original and filtered image
        d_i = torch.mean(f0_blurred - f0, dim=0)

        # Mixing image based on the difference between original and filtered image
        fmp = self.sim_params.frame_mixing_percentage
        thresh = self.sim_params.diff_threshold

        return torch.where((d_i < thresh).unsqueeze(0), fmp * f0_blurred + (1 - fmp) * f0, f0)

    def __get_shifted_height_map(self, pressing_depth_mm: float, height_map: torch.Tensor) -> torch.Tensor:
        """
        Generate the shifted height map of the gel surface by interacting the object with the gel pad model. After
        shifting, the closest point of the height map will be pressing_depth_mm below the furthest point of the gel.
        :param pressing_depth_mm: How deep the object is pressed into the gel in mm.
        :param height_map:        Height map of the object in mm.
        :return: Shifted height map in mm.
        """
        # shift the height map to interact with the object
        return height_map - height_map.amin(-1, keepdim=True).amin(-2, keepdim=True) - pressing_depth_mm.view(-1, 1, 1)

    def __compute_gel_pad_deformation(
        self, height_map: torch.Tensor, deformation: dict[str, torch.Tensor] | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Compute the deformation of the gel pad.
        :param height_map:  Height map of the object in mm.
        :param deformation: Parameters which differ between the images, see ``render_direct``.
        :return: Height map of the deformed gel pad in mm.
        """
        deformation = deformation or {}
        if self.sim_params.deform_model == "sheet":
            return self.__compute_sheet_deformation(height_map, deformation.get("sheet_length_mm"))

        pressing_depth_mm = -height_map.amin(-1).amin(-1)

        # get the contact area
        contact_mask = height_map < 0

        joined_height_map = torch.minimum(height_map, self.__get_gel_map_cached(height_map.shape[1:]))

        # contact mask which is a little smaller than the real contact mask
        mask = torch.logical_and(
            joined_height_map - self.__get_gel_map_cached(height_map.shape[1:])
            < -(pressing_depth_mm * deformation.get("contact_scale", self.sim_params.contact_scale))[..., None, None],
            contact_mask,
        )

        # approximate soft body deformation with pyramid gaussian_filter
        height_map_blurred = joined_height_map
        blur_scale = deformation.get("blur_scale")
        for sigma in zip(*self.sim_params.deform_pyramid_sigma(height_map.shape[1:])):
            if blur_scale is None:
                height_map_blurred = self.__gaussian_blur(height_map_blurred.unsqueeze(0), sigma)[0]
            else:
                height_map_blurred = self.__gaussian_blur_per_image(
                    height_map_blurred, sigma[0] * blur_scale, sigma[1] * blur_scale
                )
            height_map_blurred[mask] = joined_height_map[mask]
        # experimental: additionally smooth a narrow band around the boundary of the kept pixels, which else is a stair
        # step of whole pixels. The rest of the image stays as it is.
        if self.sim_params.contact_blend_sigma_mm > 0:
            # size of a pixel of the height map
            pixel_mm = self.sensor_params.pixmm * self.sensor_params.width / height_map.shape[2]
            sigma = (self.sim_params.contact_blend_sigma_mm / pixel_mm,) * 2
            coverage = self.__gaussian_blur(mask.float().unsqueeze(0), sigma)[0]
            band = (4.0 * coverage * (1.0 - coverage)).clamp(0.0, 1.0)  # 1 on the boundary, 0 away from it
            smooth = self.__gaussian_blur(height_map_blurred.unsqueeze(0), sigma)[0]
            height_map_blurred = torch.lerp(height_map_blurred, smooth, band)

        height_map_blurred = self.__gaussian_blur(
            height_map_blurred.unsqueeze(0),
            self.sim_params.deform_final_sigma(height_map.shape[1:]),
        )[0]

        return height_map_blurred, mask

    def __compute_sheet_deformation(
        self, height_map: torch.Tensor, length_mm: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Deformation of the gel pad as a stretched sheet over the object.
        :param height_map: Height map of the object in mm.
        :param length_mm:  Decay length per image; default: ``sheet_length_mm`` for all.
        :return: Height map of the deformed gel pad in mm and the mask of the pixels touching the object.
        """
        shape = height_map.shape[1:]
        gel_map = self.__get_gel_map_cached(shape)
        upper = height_map - gel_map
        # size of a pixel of the height map
        pixel_mm = self.sensor_params.pixmm * self.sensor_params.width / shape[1]
        deformation = stretched_sheet(
            upper,
            (self.sim_params.sheet_length_mm if length_mm is None else length_mm) / pixel_mm,
            self.sim_params.sheet_bending_mm / pixel_mm,
            self.sim_params.sheet_iterations,
        )
        contact_mask = (upper < 0) & (deformation >= upper - 1e-3)
        deformed_gel = self.__gaussian_blur(
            (gel_map + deformation).unsqueeze(0), self.sim_params.deform_final_sigma(shape)
        )[0]
        return deformed_gel, contact_mask

    def __generate_normals(self, height_map: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Get the gradient (magnitude & direction) map from the height map.
        :param height_map: Height map to compute the gradients for.
        :return: A tuple containing (1) the magnitudes and (2) the directions of the gradients.
        """
        h, w = height_map.shape[-2:]
        top = height_map[..., 0 : h - 2, 1 : w - 1]  # z(x-1,y)
        bot = height_map[..., 2:h, 1 : w - 1]  # z(x+1,y)
        left = height_map[..., 1 : h - 1, 0 : w - 2]  # z(x,y-1)
        right = height_map[..., 1 : h - 1, 2:w]  # z(x,y+1)
        dzdx = (bot - top) / 2.0
        dzdy = (right - left) / 2.0

        dzdx_norm = dzdx * height_map.shape[1] / self.height
        dzdy_norm = dzdy * height_map.shape[2] / self.width

        mag_tan = torch.sqrt(dzdx_norm**2 + dzdy_norm**2)
        grad_mag = torch.arctan(mag_tan)
        valid_mask = mag_tan != 0
        grad_dir = torch.zeros(mag_tan.shape[:-2] + (h - 2, w - 2), device=self.device)
        grad_dir[valid_mask] = torch.arctan2(
            dzdx_norm[valid_mask] / mag_tan[valid_mask],
            dzdy_norm[valid_mask] / mag_tan[valid_mask],
        )

        grad_mag = torch.nn.functional.pad(grad_mag, (1, 1, 1, 1), "replicate")
        grad_dir = torch.nn.functional.pad(grad_dir, (1, 1, 1, 1), "replicate")
        return grad_mag, grad_dir
