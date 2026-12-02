"""Detects the marker positions in a real tactile image of a marker gel.

Take an image without contact, cropped and resized like the images used on the real sensor (e.g. 320x240 from
gsrobotics). The result is a JSON file for the GelSight sensor config, used by the marker based simulation approaches::

    python scripts/tools/detect_marker_positions.py markers.png --rows 7 --cols 9

    sensor_cfg = sensor_cfg.replace(marker_positions="path/to/markers_positions.json")

A second image with the detected markers and their indices is written next to it: check it. The positions are ordered
row by row, from the top left to the bottom right.

Needs only numpy and OpenCV (no simulator).
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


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


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("image", type=Path, help="Tactile image without contact.")
    parser.add_argument("--output", type=Path, help="JSON file. Default: <image name>_positions.json")
    parser.add_argument("--darkness", type=float, default=0.75, help="Marker threshold relative to the surroundings.")
    parser.add_argument("--rows", type=int, help="Expected marker rows (checked together with --cols).")
    parser.add_argument("--cols", type=int, help="Expected marker columns.")
    args = parser.parse_args()

    image = cv2.imread(str(args.image))
    if image is None:
        raise SystemExit(f"Cannot read image '{args.image}'.")
    positions = detect_markers(image, args.darkness)
    height, width = image.shape[:2]
    print(f"Detected {len(positions)} markers in the {width}x{height} image.")
    expected = args.rows * args.cols if args.rows and args.cols else None
    if len(positions) == 0 or (expected is not None and len(positions) != expected):
        raise SystemExit(f"Expected {expected or 'at least 1'} markers: adjust --darkness. Nothing written.")

    output = args.output or args.image.with_name(f"{args.image.stem}_positions.json")
    data = {"img_res": [width, height], "positions": np.round(positions, 2).tolist()}
    output.write_text(json.dumps(data) + "\n")

    # check image, enlarged to keep the indices readable
    factor = max(1, round(960 / width))
    preview = cv2.resize(image, None, fx=factor, fy=factor, interpolation=cv2.INTER_NEAREST)
    for index, (x, y) in enumerate(positions):
        center = (round((x + 0.5) * factor), round((y + 0.5) * factor))
        cv2.drawMarker(preview, center, (0, 255, 255), cv2.MARKER_CROSS, 4 * factor, 1)
        cv2.putText(preview, str(index), (center[0] + 4, center[1] - 4), cv2.FONT_HERSHEY_PLAIN, 1.0, (255, 255, 255))
    preview_path = output.with_suffix(".png")
    if preview_path.resolve() == args.image.resolve():
        preview_path = output.with_name(f"{output.stem}_preview.png")
    cv2.imwrite(str(preview_path), preview)
    print(f"Wrote {output} and {preview_path}")


if __name__ == "__main__":
    main()
