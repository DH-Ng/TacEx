# SPDX-License-Identifier: GPL-3.0-only
"""Debug visualization of the real (sim mesh) vs. the reconstructed surface."""

from __future__ import annotations

import numpy as np
import trimesh
from pathlib import Path

from common import CameraModel

# categorical colors for the compared surfaces
C_TRUE, C_GEL, C_PRED = "#2a78d6", "#1baf7a", "#eb6834"


def _grid_mm(cam: CameraModel) -> tuple[np.ndarray, np.ndarray]:
    """Metric x/y of the pixel centers on the gel surface."""
    rx, ry = cam.rays()
    return rx * cam.gel_distance_mm, ry * cam.gel_distance_mm


def surface_mesh(cam: CameraModel, height_mm: np.ndarray, stride: int = 1) -> trimesh.Trimesh:
    """Triangle mesh (camera frame, mm) of a height map."""
    rx, ry = cam.rays()
    z = cam.gel_distance_mm + height_mm
    vertices = np.dstack([rx * z, ry * z, z])[::stride, ::stride]
    h, w = vertices.shape[:2]
    idx = np.arange(h * w).reshape(h, w)
    a, b, c, d = idx[:-1, :-1], idx[:-1, 1:], idx[1:, :-1], idx[1:, 1:]
    # winding such that the normals point towards the object (+z)
    faces = np.concatenate([np.stack([a, b, c], -1).reshape(-1, 3), np.stack([b, d, c], -1).reshape(-1, 3)])
    return trimesh.Trimesh(vertices.reshape(-1, 3), faces, process=False)


def save_meshes(stem: Path, cam: CameraModel, true_h: np.ndarray, pred_h: np.ndarray):
    """Writes ``<stem>_sim.ply`` (green) and ``<stem>_reconstructed.ply`` (red) for a mesh viewer."""
    for suffix, height, color in (("sim", true_h, (40, 180, 80, 255)), ("reconstructed", pred_h, (230, 80, 40, 255))):
        mesh = surface_mesh(cam, height)
        mesh.visual.vertex_colors = np.tile(color, (len(mesh.vertices), 1))
        mesh.export(f"{stem}_{suffix}.ply")


def save_figure(
    path: Path,
    cam: CameraModel,
    title: str,
    image_bgr: np.ndarray,
    true_h: np.ndarray,
    penetration: np.ndarray,
    gel_h: np.ndarray,
    pred_h: np.ndarray,
    metrics: dict,
):
    """Tactile image, height maps, error map, cross sections through the deepest point and 3D surfaces."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    x, y = _grid_mm(cam)
    extent = (x[0, 0], x[0, -1], y[-1, 0], y[0, 0])
    fig = plt.figure(figsize=(17, 12))
    grid = fig.add_gridspec(3, 4, height_ratios=[1, 0.8, 1.3])

    vmin = min(true_h.min(), pred_h.min(), -0.05)
    vmax = max(true_h.max(), pred_h.max(), 0.0)
    ax = fig.add_subplot(grid[0, 0])
    ax.imshow(image_bgr[..., ::-1], extent=extent)
    ax.set_title("tactile image")
    for col, (name, height) in enumerate((("sim mesh", true_h), ("reconstructed", pred_h)), start=1):
        ax = fig.add_subplot(grid[0, col])
        im = ax.imshow(height, extent=extent, cmap="viridis", vmin=vmin, vmax=vmax)
        ax.set_title(f"{name}: height (mm)")
        fig.colorbar(im, ax=ax, fraction=0.035)
    error = pred_h - true_h
    limit = max(float(np.abs(error).max()), 1e-3)
    ax = fig.add_subplot(grid[0, 3])
    im = ax.imshow(error, extent=extent, cmap="RdBu_r", vmin=-limit, vmax=limit)
    ax.contour(x, y, penetration, levels=[0.02], colors="black", linewidths=0.7)
    ax.set_title("reconstructed - sim mesh (mm)\nblack: contact outline")
    fig.colorbar(im, ax=ax, fraction=0.035)

    # center of the deepest region, so the sections also cross flat bottoms in the middle
    rows, cols = np.nonzero(penetration >= penetration.max() - 0.02)
    row, col = int(np.median(rows)), int(np.median(cols))
    sections = (("x", x[row], (row, slice(None))), ("y", y[:, col], (slice(None), col)))
    for i, (axis, coord, index) in enumerate(sections):
        ax = fig.add_subplot(grid[1, 2 * i : 2 * i + 2])
        ax.plot(coord, true_h[index], color=C_TRUE, lw=2, label="sim mesh")
        ax.plot(coord, gel_h[index], color=C_GEL, lw=1.5, ls="--", label="deformed gel (Taxim)")
        ax.plot(coord, pred_h[index], color=C_PRED, lw=1.5, label="reconstructed")
        ax.set_xlabel(f"{axis} (mm)")
        ax.set_ylabel("height (mm)")
        ax.set_title(f"cross section along {axis}")
        ax.grid(alpha=0.3)
        ax.legend()

    s = 4  # stride of the 3D plots
    views = (("sim mesh", [(true_h, C_TRUE)]), ("reconstructed", [(pred_h, C_PRED)]))
    views += (("overlay", [(true_h, C_TRUE), (pred_h, C_PRED)]),)
    for i, (name, surfaces) in enumerate(views):
        position = grid[2, i] if i < 2 else grid[2, 2:]
        ax = fig.add_subplot(position, projection="3d")
        for height, color in surfaces:
            if len(surfaces) == 1:
                ax.plot_surface(x[::s, ::s], y[::s, ::s], height[::s, ::s], color=color, linewidth=0, antialiased=False)
            else:
                ax.plot_wireframe(x[::s, ::s], y[::s, ::s], height[::s, ::s], color=color, linewidth=0.5, alpha=0.7)
        ax.set_zlim(vmin, vmax + 0.1)
        ax.set_box_aspect((x.max() - x.min(), y.max() - y.min(), 6.0))  # height exaggerated
        ax.view_init(elev=35, azim=-60)
        ax.set_title(f"{name} (height exaggerated)")

    fig.suptitle(
        f"{title}   |   contact: MAE {metrics['object_mae_mm']:.3f} mm, RMSE {metrics['object_rmse_mm']:.3f} mm,"
        f" normals {metrics['object_normal_error_deg']:.1f} deg   |   vs. gel: RMSE {metrics['gel_rmse_mm']:.3f} mm"
    )
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


class SurfaceMarkers:
    """Point clouds of the real (green) and reconstructed (red) surface, shown beside each sensor in the viewport."""

    def __init__(self, cam: CameraModel, env_origins: np.ndarray, stride: int = 4, z_scale: float = 3.0):
        import isaaclab.sim as sim_utils
        from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg

        def sphere(color):
            return sim_utils.SphereCfg(radius=1.2e-4, visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=color))

        self.markers = VisualizationMarkers(
            VisualizationMarkersCfg(
                prim_path="/Visuals/surface_reconstruction",
                markers={"true": sphere((0.1, 0.8, 0.2)), "reconstructed": sphere((0.9, 0.2, 0.1))},
            )
        )
        x, y = _grid_mm(cam)
        self.stride, self.z_scale = stride, z_scale
        self.xy = np.dstack([x, y])[::stride, ::stride].reshape(-1, 2) / 1000.0
        self.env_origins = env_origins
        # beside the sensor, outside of its camera frustum (the markers must not appear in the depth image)
        self.offset = np.array([0.03, 0.0, 0.03])
        self.surfaces: dict[int, tuple[np.ndarray, np.ndarray]] = {}

    def update(self, surfaces: list[tuple[int, np.ndarray, np.ndarray]]):
        """Updates the envs in ``surfaces``: ``(env_id, true height map, reconstructed height map)`` in mm."""
        for env_id, true_h, pred_h in surfaces:
            self.surfaces[env_id] = (true_h, pred_h)
        points, indices = [], []
        for env_id, heights in self.surfaces.items():
            for marker, height in enumerate(heights):
                z = height[:: self.stride, :: self.stride].reshape(-1, 1) / 1000.0 * self.z_scale
                points.append(np.hstack([self.xy, z]) + self.env_origins[env_id] + self.offset)
                indices.append(np.full(len(z), marker))
        if points:
            self.markers.visualize(translations=np.concatenate(points), marker_indices=np.concatenate(indices))
