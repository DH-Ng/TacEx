"""Detects the markers in a tactile image of a marker gel and fits their appearance.

Needs only numpy and OpenCV (the fit also scipy): ``scripts/tools/detect_marker_positions.py`` loads this file without the package.
"""

from __future__ import annotations

import numpy as np

import cv2


def detect_markers(image: np.ndarray, darkness: float = 0.75, min_area_fraction: float = 0.3) -> np.ndarray:
    """Centers (M, 2) as (x, y) pixels of the dark markers in a tactile image (H, W, 3), ordered row by row.

    A pixel belongs to a marker if its brightest channel is below ``darkness`` times the mean around it. Blobs smaller
    than ``min_area_fraction`` times (or larger than 3 times) the typical marker are ignored. The center of a marker is
    weighted by how dark its pixels are, which gives sub pixel positions.
    """
    scale = image.shape[1] / 320.0
    brightness = image.max(axis=2).astype(np.float32) if image.ndim == 3 else image.astype(np.float32)
    local_mean = cv2.GaussianBlur(brightness, (0, 0), 20.0 * scale)
    dark = (brightness < darkness * local_mean).astype(np.uint8)
    # close bright reflections inside the markers, remove single noise pixels
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    dark = cv2.morphologyEx(cv2.morphologyEx(dark, cv2.MORPH_CLOSE, kernel), cv2.MORPH_OPEN, kernel)

    num, labels, stats, _ = cv2.connectedComponentsWithStats(dark)
    areas = stats[1:, cv2.CC_STAT_AREA]
    candidates = areas[areas >= 8 * scale**2]
    if len(candidates) == 0:
        return np.zeros((0, 2))
    typical = np.median(candidates)

    weight = np.clip(local_mean - brightness, 0.0, None)
    centers = []
    for label in range(1, num):
        area = stats[label, cv2.CC_STAT_AREA]
        if not max(8 * scale**2, min_area_fraction * typical) <= area <= 3 * typical:
            continue
        y, x = np.nonzero(labels == label)
        w = weight[y, x] + 1e-6
        centers.append((np.average(x, weights=w), np.average(y, weights=w)))
    return sort_row_major(np.array(centers).reshape(-1, 2))


def sort_row_major(points: np.ndarray) -> np.ndarray:
    """Points (M, 2) of a (slightly rotated) grid, ordered row by row from the top left."""
    if len(points) < 3:
        return points[np.lexsort((points[:, 0], points[:, 1]))]
    offsets = points[None, :, :] - points[:, None, :]
    distance = np.linalg.norm(offsets, axis=-1)
    np.fill_diagonal(distance, np.inf)
    nearest = offsets[np.arange(len(points)), distance.argmin(axis=1)]
    spacing = np.median(distance.min(axis=1))
    # rotation of the grid: angle of the neighbor directions, which repeats every 90 degrees
    angles = 4.0 * np.arctan2(nearest[:, 1], nearest[:, 0])
    angle = np.arctan2(np.sin(angles).mean(), np.cos(angles).mean()) / 4.0
    upright = points @ np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])

    order = np.argsort(upright[:, 1])
    breaks = np.nonzero(np.diff(upright[order, 1]) > spacing / 2)[0] + 1
    rows = [row[np.argsort(upright[row, 0])] for row in np.split(order, breaks)]
    return points[np.concatenate(rows)]


def fit_marker_appearance(image: np.ndarray, positions: np.ndarray | None = None) -> dict:
    """Size, edge blur and color of the dots in a tactile image without contact.

    Every marker is fitted with a soft edged disk on a uniform background, the result is the median over the markers.

    Args:
        image: (H, W, 3) BGR image, as read by OpenCV.
        positions: (M, 2) marker pixels (x, y) in the image. Detected if None.

    Returns:
        ``radius_px``, ``softness_px`` (pixels of a 320 px wide image) and ``color`` (RGB in [0, 1]), the fields of
        :class:`~tacex.utils.MarkerImageCfg`.

    Raises:
        ValueError: If the radius or edge blur ends at a limit of the fit, e.g. for a blurred image.
    """
    from scipy.optimize import least_squares
    from scipy.special import erfc

    positions = detect_markers(image) if positions is None else np.asarray(positions, dtype=np.float64)
    scale = 320.0 / image.shape[1]
    image = cv2.resize(image, (320, round(image.shape[0] * scale)), interpolation=cv2.INTER_AREA)
    image = image[..., ::-1].astype(np.float64) / 255.0
    positions = (positions + 0.5) * scale - 0.5
    if len(positions) < 2:
        raise ValueError("The fit needs at least 2 markers.")
    # patch around each marker: as large as possible without reaching into the neighbors
    distance = np.linalg.norm(positions[None] - positions[:, None], axis=-1)
    np.fill_diagonal(distance, np.inf)
    half = int(np.clip(0.45 * np.median(distance.min(axis=1)), 5, 16))
    yy, xx = np.mgrid[-half : half + 1, -half : half + 1]

    fits = []
    for x, y in positions:
        col, row = round(x), round(y)
        patch = image[max(row - half, 0) : row + half + 1, max(col - half, 0) : col + half + 1]
        if patch.shape[:2] != xx.shape:
            continue  # cut off by the image border

        def residual(p):
            alpha = 0.5 * erfc((np.hypot(xx - p[0], yy - p[1]) - p[2]) / (np.sqrt(2.0) * p[3]))
            return (p[4:7] * (1.0 - alpha[..., None]) + p[7:10] * alpha[..., None] - patch).ravel()

        start = [x - col, y - row, 0.5 * half, 1.0, *np.median(patch, axis=(0, 1)), *patch[half, half]]
        lower = [-3.0, -3.0, 1.0, 0.2] + [0.0] * 6
        upper = [3.0, 3.0, float(half), 3.0] + [1.0] * 6
        fit = least_squares(residual, np.clip(start, lower, upper), bounds=(lower, upper), loss="soft_l1", f_scale=0.05)
        fits.append(fit.x)
    if not fits:
        raise ValueError("All markers are cut off by the image border.")
    median = np.median(fits, axis=0)
    # (a sharp edge, i.e. the smallest blur, is fine)
    if not 1.1 < median[2] < half - 0.1 or median[3] > 2.9:
        raise ValueError(
            f"The dot fit failed: radius {median[2]:.1f} px (limits 1 to {half}), edge blur {median[3]:.1f} px (limit"
            " 3). Use a sharp image without contact."
        )
    return {
        "radius_px": round(float(median[2]), 2),
        "softness_px": round(float(median[3]), 2),
        "color": tuple(round(float(v), 3) for v in median[7:10]),
    }
