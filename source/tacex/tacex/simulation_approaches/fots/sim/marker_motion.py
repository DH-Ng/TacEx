# Modified version of the source code from:
# @article{zhao2024fots,
#   title={FOTS: A Fast Optical Tactile Simulator for Sim2Real Learning of Tactile-motor Robot Manipulation Skills},
#   author={Zhao, Yongqiang and Qian, Kun and Duan, Boyi and Luo, Shan},
#   journal={IEEE Robotics and Automation Letters},
#   year={2024}
# }
# Ref.: https://github.com/Rancho-zhao/FOTS/tree/main
#
# Main changes:
# - rewrote computations to be more akin to the equations in the paper
# - added delta s_max and delta theta_max to clip the marker motion
# - vectorized over markers and sensors with torch, so that it runs on the GPU
# - #todo twist of several objects (currently, can only use FOTS for single object)

import math
import numpy as np
import torch

import cv2


def deform_at_resolution(deform, height_map: torch.Tensor, res: tuple[int, int] | None):
    """Runs the gel deformation at a lower resolution and scales the result back up, which is much faster.

    :param deform:     Maps shifted height maps (N, H, W) to the deformed gel (N, H, W) and the contact mask.
    :param height_map: Shifted height maps (N, H, W) in mm.
    :param res:        (width, height) to deform at; None for the resolution of the height map.
    :return: Deformed gel and contact mask at the resolution of the height map.
    """
    size = tuple(height_map.shape[1:])
    if res is None or (res[1], res[0]) == size:
        return deform(height_map)

    def resize(x, size):
        return torch.nn.functional.interpolate(x[:, None], size=size, mode="bilinear", align_corners=False)[:, 0]

    low = resize(height_map, (res[1], res[0]))
    # the resize flattens sharp tips: keep the deepest point at the pressing depth
    low = low + (height_map.amin(dim=(1, 2)) - low.amin(dim=(1, 2)))[:, None, None]
    deformed, mask = deform(low)
    return resize(deformed, size), resize(mask.float(), size) > 0.5


class MarkerMotion:
    def __init__(
        self,
        frame0_blur,
        lamb,
        mm2pix=15.7729,  # FOTS default is 19.58, we use 1/0.0634 = 15.7729 (see https://github.com/gelsightinc/gsrobotics/tree/main?tab=readme-ov-file#1-what-is-the-mm-to-pixel-conversion-value)
        num_markers_col=9,
        num_markers_row=11,
        tactile_img_width=320,
        tactile_img_height=240,
        x0=0,
        y0=0,
        is_flow=True,
        marker_positions=None,
        dilate_scale=0.001,
        shear_max=10.0,
    ):
        self.frame0_blur = frame0_blur

        self.lamb = lamb
        self.shear_max = shear_max
        """Largest shear displacement in pixels (length of the vector)."""
        self.dilate_scale = dilate_scale
        """Gain of the dilation: displacement per mm of deformed gel height and pixel of distance."""

        self.mm2pix = mm2pix
        self.num_markers_col = num_markers_col
        self.num_markers_row = num_markers_row
        self.tactile_img_width = tactile_img_width
        self.tactile_img_height = tactile_img_height

        self.contact = []
        self.moving = False
        self.rotation = False

        self.mkr_rng = 0.5

        self.x = np.arange(0, self.tactile_img_width, 1)  # x is column-wise defined
        self.y = np.arange(0, self.tactile_img_height, 1)  # y is row-wise defined
        self.xx, self.yy = np.meshgrid(self.x, self.y)

        # self.xx_init, self.yy_init = np.meshgrid(self.x, self.y)

        if marker_positions is not None:
            # explicit marker layout (M, 2) as (x, y) pixels instead of the regular grid: handled as one row of M markers
            positions = np.asarray(marker_positions, dtype=np.float32)
            self.num_markers_col, self.num_markers_row = len(positions), 1
            self.init_marker_x_pos = positions[None, :, 0].copy()
            self.init_marker_y_pos = positions[None, :, 1].copy()
        else:
            # compute marker indices based on number of markers per column/row and image shape
            marker_x_idx = np.linspace(x0, self.tactile_img_width - x0, self.num_markers_col, dtype=int)
            marker_y_idx = np.linspace(y0, self.tactile_img_height - y0, self.num_markers_row, dtype=int)
            # marker_x_idx = np.arange(int(self.tactile_img_width/self.num_markers_col), self.tactile_img_width - int(self.tactile_img_width/self.num_markers_col), int(self.tactile_img_width/self.num_markers_col))
            # marker_y_idx = np.arange(int(self.tactile_img_height/self.num_markers_row), self.tactile_img_height - int(self.tactile_img_height/self.num_markers_row), int(self.tactile_img_height/self.num_markers_row))

            marker_x_idx, marker_y_idx = np.meshgrid(marker_x_idx, marker_y_idx)
            self.marker_x_idx = (marker_x_idx.reshape([1, -1])[0]).astype(np.int16)
            self.marker_y_idx = (marker_y_idx.reshape([1, -1])[0]).astype(np.int16)

            self.init_marker_x_pos = self.xx[self.marker_y_idx, self.marker_x_idx].reshape(
                [self.num_markers_row, self.num_markers_col]
            )
            self.init_marker_y_pos = self.yy[self.marker_y_idx, self.marker_x_idx].reshape(
                [self.num_markers_row, self.num_markers_col]
            )

        self._markers = np.stack((self.init_marker_x_pos, self.init_marker_y_pos), axis=-1).reshape(-1, 2)
        self._markers = self._markers.astype(np.float32)

        self.marker_x_pos = self.init_marker_x_pos
        self.marker_y_pos = self.init_marker_y_pos

    def displacement(self, height, contact_mask, start, current, shear=None, centre=None):
        """Marker displacements of a batch of sensors, on the device of ``height``.

        Args:
            height: Height of the deformed gel, (N, H, W) in mm. Only differences within one image count.
            contact_mask: Contact area, (N, H, W).
            start: Contact ``(x, y, theta)`` when the contact began, (N, 3): mm from the image centre and rad.
            current: The same now, (N, 3).
            shear: How far the object slid over the gel since the contact began, (N, 2) in mm along x and y of the
                image. If None, it is how far the contact centre moved.
            centre: Point around which shear and twist fall off, (N, 2) in mm from the image centre (``G`` of the FOTS
                paper). If None: the shear around the start of the contact, the twist around its current centre.

        Returns:
            Displacement from the initial marker positions, (N, M, 2) in pixels.
        """
        device = height.device
        half = torch.tensor([self.tactile_img_width / 2, self.tactile_img_height / 2], device=device)
        markers = torch.as_tensor(self._markers, device=device)  # (M, 2) as (x, y)
        pixel = markers.long()
        inside = (
            (pixel[:, 0] >= 0) & (pixel[:, 0] < self.tactile_img_width)
            & (pixel[:, 1] >= 0) & (pixel[:, 1] < self.tactile_img_height)
        )  # fmt: skip
        x, y = pixel[:, 0].clamp(0, self.tactile_img_width - 1), pixel[:, 1].clamp(0, self.tactile_img_height - 1)
        touching = (contact_mask[:, y, x] == 1) & inside  # (N, M): markers in contact
        heights = (height[:, y, x] - height.amin(dim=(1, 2))[:, None]) * touching

        # dilation under normal load: every marker in contact pushes the others away
        offset = markers[:, None, :] - pixel[None, :, :].float()  # (M, M, 2): marker m from contact marker i
        weights = torch.exp(-self.lamb[0] * (offset**2).sum(-1))[..., None] * offset
        moved = self.dilate_scale * torch.stack([heights @ weights[..., k].T for k in range(2)], dim=-1)

        # shear (limited to shear_max pixels, eq. 12 of the paper); the contact centre is only known to whole pixels
        if shear is None:
            shear = ((current[:, :2] - start[:, :2]) * self.mm2pix).trunc()
        else:
            shear = shear * self.mm2pix
        length = torch.linalg.vector_norm(shear, dim=-1, keepdim=True)
        shear = shear * (self.shear_max / length.clamp(min=self.shear_max))
        shear_centre = start[:, :2] if centre is None else centre
        offset = markers - (shear_centre * self.mm2pix + half).trunc()[:, None, :]
        moved = moved + shear[:, None, :] * torch.exp(-self.lamb[1] * (offset**2).sum(-1, keepdim=True))

        # twist: displacement is the rotated minus the original offset from the current contact
        theta_max = 60 / 180 * math.pi
        theta = current[:, 2] - start[:, 2]
        theta = torch.atan2(torch.sin(theta), torch.cos(theta)).clamp(-theta_max, theta_max)[:, None]  # wrapped
        twist_centre = current[:, :2] if centre is None else centre
        offset = markers - (twist_centre * self.mm2pix + half).trunc()[:, None, :]
        ox, oy = offset[..., 0], offset[..., 1]
        rotated = torch.stack(
            [ox * (torch.cos(theta) - 1) - oy * torch.sin(theta), ox * torch.sin(theta) + oy * (torch.cos(theta) - 1)],
            dim=-1,
        )
        moved = moved + rotated * torch.exp(-self.lamb[2] * (offset**2).sum(-1, keepdim=True))

        # without a marker in contact nothing moves
        return moved * touching.any(dim=1)[:, None, None]

    def _generate(self, xx, yy):
        img = np.zeros_like(self.frame0_blur.copy())

        for i in range(self.num_markers_col):
            for j in range(self.num_markers_row):
                ini_r = int(self.init_marker_y_pos[j, i])
                ini_c = int(self.init_marker_x_pos[j, i])
                r = int(yy[j, i])
                c = int(xx[j, i])
                if r >= self.tactile_img_height or r < 0 or c >= self.tactile_img_width or c < 0:
                    continue

                k = 5

                pt1 = (ini_c, ini_r)
                pt2 = (c + k * (c - ini_c), r + k * (r - ini_r))
                color = (0, 255, 0)
                cv2.arrowedLine(img, pt1, pt2, color, 2, tipLength=0.2)

        img = img[: self.tactile_img_height, : self.tactile_img_width]
        return img

    def marker_sim(self, depth_map, contact_mask, traj, shear=None, centre=None):
        """Marker positions (x, y), each (rows, cols), of one sensor: numpy wrapper around :meth:`displacement`.

        ``traj`` is a list of contact poses ``[x, y, theta]``; only the first and the last one count. ``shear``: see
        :meth:`displacement`, (2,) in mm; ``centre`` likewise.
        """
        first, last = (traj[0], traj[-1]) if len(traj) >= 2 else ([0.0] * 3, [0.0] * 3)
        moved = self.displacement(
            torch.as_tensor(np.asarray(depth_map), dtype=torch.float32)[None],
            torch.as_tensor(np.asarray(contact_mask))[None],
            torch.tensor([first], dtype=torch.float32),
            torch.tensor([last], dtype=torch.float32),
            None if shear is None else torch.tensor(np.asarray(shear), dtype=torch.float32)[None],
            None if centre is None else torch.tensor(np.asarray(centre), dtype=torch.float32)[None],
        )[0].numpy()
        grid = (self.num_markers_row, self.num_markers_col, 2)
        moved = moved.reshape(grid)
        return self.init_marker_x_pos + moved[..., 0], self.init_marker_y_pos + moved[..., 1]
