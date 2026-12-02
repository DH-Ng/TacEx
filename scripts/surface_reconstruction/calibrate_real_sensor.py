# SPDX-License-Identifier: GPL-3.0-only
"""Guided collection and annotation of ball presses on a real sensor, pressed by hand.

The script shows where and how deep to press a ball. The contact circle is detected in the image, so the label is what
was actually pressed; the target only makes sure that the whole sensor and all depths are covered. Does not need Isaac
Sim, but the ``gelsight`` package (``gsrobotics``) for the camera. Images are cropped and resized like
``gelsight``'s ``GelSightMini``; ``--mm_per_pixel`` refers to these images.

Output (``--calib_dir``, for ``train_model.py`` and ``compare_models.py``)::

    background.png                  image without contact
    catalog.csv                     experiment_reldir, diameter(mm)
    <diameter>mm/<n>/gelsight.png   tactile image
    <diameter>mm/<n>/label.npz      center, radius (px) and extra: target_center, target_radius, residual_px,
                                    depth_mm, mm_per_pixel
    <diameter>mm/<n>/preview.png    image with the labeled circle
    sensor.json                     camera_width, camera_height, border_fraction, mm_per_pixel

Run it again with another ``--ball_diameter`` and the same ``--calib_dir`` to add a second ball.

Keys: SPACE save, n new target, u undo the last save, + / - adjust the detected radius, [ ] adjust the detection
threshold, b retake the background, d toggle the difference view, q quit.

Usage:
    python calibrate_real_sensor.py --calib_dir CALIB_DIR --ball_diameter 6.0 --mm_per_pixel 0.0634
"""

from __future__ import annotations

import argparse
import csv
import json
import numpy as np
import shutil
import time
from dataclasses import dataclass
from pathlib import Path

import cv2

WINDOW = "calibration"
NUM_RAYS = 90
MIN_RADIUS_PX = 6.0


@dataclass
class Circle:
    center: np.ndarray
    """(x, y) in pixel indices."""
    radius: float
    residual: float = 0.0
    """RMS distance (px) of the edge points to the circle."""


def fit_circle(points: np.ndarray) -> tuple[np.ndarray, float]:
    """Algebraic least squares circle through points (N, 2)."""
    a = np.column_stack([2.0 * points, np.ones(len(points))])
    solution = np.linalg.lstsq(a, (points**2).sum(1), rcond=None)[0]
    center = solution[:2]
    return center, float(np.sqrt(max(solution[2] + center @ center, 0.0)))


def difference(image: np.ndarray, background: np.ndarray) -> np.ndarray:
    """Smoothed color difference (H, W) in 8 bit levels."""
    diff = image.astype(np.float32) - background.astype(np.float32)
    return np.linalg.norm(cv2.GaussianBlur(diff, (0, 0), 1.5), axis=-1)


def detect_contact(
    image: np.ndarray, background: np.ndarray, threshold: float = 12.0, edge_fraction: float = 0.65
) -> Circle | None:
    """Contact circle of a ball press, None if there is no clear one.

    The largest region differing from the background by more than ``threshold`` gives a first circle. The slope of the
    gel, and with it the color difference, is largest at the contact edge. So on rays from the center, the edge is where
    the difference has dropped to ``edge_fraction`` of the ray's maximum, outwards of that maximum. A circle is fitted
    to these points, ignoring outliers, and the search is repeated around it.
    """
    diff = difference(image, background)
    mask = (diff > threshold).astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    mask = cv2.morphologyEx(cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel), cv2.MORPH_OPEN, kernel)
    contours = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea)
    if cv2.contourArea(contour) < np.pi * MIN_RADIUS_PX**2:
        return None
    center, radius = cv2.minEnclosingCircle(cv2.convexHull(contour))
    center = np.array(center)

    h, w = diff.shape
    angles = np.linspace(0, 2 * np.pi, NUM_RAYS, endpoint=False)
    for _ in range(4):
        radii = np.arange(0.25 * radius, 1.4 * radius, 0.5)
        x = center[0] + np.cos(angles)[:, None] * radii
        y = center[1] + np.sin(angles)[:, None] * radii
        profile = cv2.remap(diff, x.astype(np.float32), y.astype(np.float32), cv2.INTER_LINEAR)
        inside = (x >= 0) & (x <= w - 1) & (y >= 0) & (y <= h - 1)
        points = []
        for ray in range(NUM_RAYS):
            values = np.where(inside[ray], profile[ray], 0.0)
            peak = int(np.argmax(values))
            below = np.nonzero(values[peak:] < edge_fraction * values[peak])[0]
            if values[peak] < 0.5 * threshold or len(below) == 0:
                continue
            edge = peak + below[0]
            # rays whose contact leaves the image have no edge
            if inside[ray, edge]:
                points.append((x[ray, edge - 1 : edge + 1].mean(), y[ray, edge - 1 : edge + 1].mean()))
        if len(points) < NUM_RAYS // 4:
            return None
        points = np.array(points)
        keep = np.ones(len(points), dtype=bool)
        for _ in range(5):
            center, radius = fit_circle(points[keep])
            error = np.abs(np.linalg.norm(points - center, axis=1) - radius)
            keep = error < max(2.0 * np.median(error), 1.0)
        if radius < MIN_RADIUS_PX or radius > w:
            return None
    residual = float(np.sqrt(np.mean(error[keep] ** 2)))
    if keep.sum() < NUM_RAYS // 5 or residual > max(0.08 * radius, 2.0):
        return None
    return Circle(center, float(radius), residual)


def contact_radius_px(ball_diameter: float, depth_mm: float, mm_per_pixel: float) -> float:
    radius = ball_diameter / 2.0
    return float(np.sqrt(radius**2 - (radius - depth_mm) ** 2) / mm_per_pixel)


def make_targets(
    rng: np.random.Generator,
    num: int,
    width: int,
    height: int,
    ball_diameter: float,
    depth_range: tuple[float, float],
    mm_per_pixel: float,
) -> list[tuple[Circle, float]]:
    """``num`` (circle, depth) targets: positions on a jittered grid over the sensor, depths evenly spread."""
    low, high = depth_range
    # the labels need a contact smaller than the ball radius, with some margin
    high = min(high, 0.6 * ball_diameter / 2.0)
    low = min(low, high)
    columns = int(np.ceil(np.sqrt(num * width / height)))
    rows = int(np.ceil(num / columns))
    cells = rng.permutation(columns * rows)[:num]
    depths = rng.permutation(low + (np.arange(num) + rng.random(num)) / num * (high - low))
    targets = []
    for cell, depth in zip(cells, depths):
        radius = contact_radius_px(ball_diameter, depth, mm_per_pixel)
        position = np.array([cell % columns, cell // columns]) + rng.random(2)
        # centers reach close to the border, but the circle stays mostly visible
        margin = np.minimum(radius + 2, [width / 2, height / 2])
        center = margin + position / [columns, rows] * ([width, height] - 2 * margin)
        targets.append((Circle(center, radius), float(depth)))
    return targets


class Session:
    """State of a collection run; independent of the camera and the window."""

    def __init__(self, args: argparse.Namespace, background: np.ndarray):
        self.args = args
        self.root = Path(args.calib_dir)
        self.height, self.width = background.shape[:2]
        self.background = background
        self.rng = np.random.default_rng(args.seed)
        self.targets: list[tuple[Circle, float]] = []
        self.saved: list[str] = []
        self.threshold = args.threshold
        self.radius_offset = 0.0
        self.show_difference = False
        self.message = ""
        self.stable: list[Circle] = []
        self.armed = True
        """Auto save waits until the ball was lifted after the last save."""
        self.image = background
        self.detection: Circle | None = None
        self.subdir = f"{args.ball_diameter:.3f}mm"
        self.root.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(self.root / "background.png"), background)

    @property
    def done(self) -> bool:
        return len(self.saved) >= self.args.num_targets

    def target(self) -> tuple[Circle, float]:
        if not self.targets:
            self.targets = make_targets(
                self.rng,
                max(self.args.num_targets - len(self.saved), 1),
                self.width,
                self.height,
                self.args.ball_diameter,
                self.args.depth_range_mm,
                self.args.mm_per_pixel,
            )
        return self.targets[0]

    def hints(self) -> tuple[bool, str]:
        """Whether the detected contact matches the target, and what to change otherwise."""
        if self.detection is None:
            return False, "press the ball into the circle"
        target = self.target()[0]
        offset = target.center - self.detection.center
        hints = []
        if np.linalg.norm(offset) > self.args.center_tolerance_px:
            if abs(offset[0]) > 0.7 * self.args.center_tolerance_px:
                hints.append(f"move {'right' if offset[0] > 0 else 'left'} {abs(offset[0]):.0f}px")
            if abs(offset[1]) > 0.7 * self.args.center_tolerance_px:
                hints.append(f"move {'down' if offset[1] > 0 else 'up'} {abs(offset[1]):.0f}px")
        if abs(self.detection.radius - target.radius) > self.args.radius_tolerance * target.radius:
            word = "deeper" if self.detection.radius < target.radius else "lighter"
            hints.append(f"press {word} (r {self.detection.radius:.0f}/{target.radius:.0f}px)")
        return not hints, ", ".join(hints) or "good - hold"

    def update(self, image: np.ndarray):
        """Processes a new camera frame."""
        self.image = image
        self.detection = detect_contact(image, self.background, self.threshold)
        if self.detection is None:
            self.armed = True
            self.stable.clear()
            return
        self.detection.radius = max(self.detection.radius + self.radius_offset, 1.0)
        if not (self.args.auto_save and self.armed and self.hints()[0]):
            self.stable.clear()
            return
        self.stable.append(self.detection)
        self.stable = self.stable[-self.args.stable_frames :]
        centers = np.array([c.center for c in self.stable])
        radii = np.array([c.radius for c in self.stable])
        if len(self.stable) == self.args.stable_frames and np.ptp(centers, axis=0).max() < 2 and np.ptp(radii) < 2:
            self.save()

    def save(self):
        circle = self.detection
        if circle is None:
            self.message = "nothing saved: no contact detected"
            return
        ball_radius_px = self.args.ball_diameter / 2.0 / self.args.mm_per_pixel
        if circle.radius >= 0.95 * ball_radius_px:
            self.message = "nothing saved: contact as large as the ball, wrong diameter or mm_per_pixel?"
            return
        index = 0
        while (self.root / self.subdir / str(index)).exists():
            index += 1
        reldir = f"{self.subdir}/{index}"
        folder = self.root / reldir
        folder.mkdir(parents=True)
        target, _ = self.target()
        depth = (ball_radius_px - np.sqrt(ball_radius_px**2 - circle.radius**2)) * self.args.mm_per_pixel
        cv2.imwrite(str(folder / "gelsight.png"), self.image)
        np.savez(
            folder / "label.npz",
            center=circle.center,
            radius=circle.radius,
            target_center=target.center,
            target_radius=target.radius,
            residual_px=circle.residual,
            depth_mm=depth,
            mm_per_pixel=self.args.mm_per_pixel,
        )
        preview = self.image.copy()
        draw_circle(preview, circle, (0, 255, 0), 1.0)
        cv2.imwrite(str(folder / "preview.png"), preview)
        catalog = self.root / "catalog.csv"
        new = not catalog.is_file()
        with open(catalog, "a", newline="") as f:
            writer = csv.writer(f, lineterminator="\n")
            if new:
                writer.writerow(["experiment_reldir", "diameter(mm)"])
            writer.writerow([reldir, self.args.ball_diameter])
        self.saved.append(reldir)
        self.targets.pop(0)
        self.armed = False
        self.stable.clear()
        self.radius_offset = 0.0
        self.message = f"saved {reldir} (depth {depth:.2f} mm) - lift the ball"

    def undo(self):
        """Removes the last sample saved in this run."""
        if not self.saved:
            self.message = "nothing to undo"
            return
        reldir = self.saved.pop()
        shutil.rmtree(self.root / reldir)
        catalog = self.root / "catalog.csv"
        lines = catalog.read_text().splitlines(keepends=True)
        catalog.write_text("".join(line for line in lines if not line.startswith(f"{reldir},")))
        self.targets = []
        self.message = f"removed {reldir}"

    def handle_key(self, key: int):
        if key == ord(" "):
            self.save()
        elif key == ord("u"):
            self.undo()
        elif key == ord("n"):
            self.target()
            self.targets.pop(0)
        elif key in (ord("+"), ord("=")):
            self.radius_offset += 1.0
        elif key == ord("-"):
            self.radius_offset -= 1.0
        elif key == ord("["):
            self.threshold = max(self.threshold - 1.0, 2.0)
        elif key == ord("]"):
            self.threshold += 1.0
        elif key == ord("d"):
            self.show_difference = not self.show_difference

    def render(self) -> np.ndarray:
        """Window content: the (difference) image with target and detection, and a status bar."""
        scale = self.args.display_scale
        if self.show_difference:
            diff = self.image.astype(np.float32) - self.background.astype(np.float32)
            view = np.clip(diff * 3 + 127, 0, 255).astype(np.uint8)
        else:
            view = self.image
        view = cv2.resize(view, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
        matches, hint = self.hints() if not self.done else (False, "all targets collected - press q")
        if not self.done:
            draw_circle(view, self.target()[0], (0, 255, 255), scale, dashed=True)
        if self.detection is not None:
            draw_circle(view, self.detection, (0, 255, 0) if matches else (255, 255, 255), scale)
        bar = np.zeros((90, view.shape[1], 3), np.uint8)
        depth = "" if self.done else f"   target depth {self.target()[1]:.2f} mm"
        lines = [
            (f"{len(self.saved)}/{self.args.num_targets}{depth}   threshold {self.threshold:.0f}", (200, 200, 200)),
            (hint, (0, 255, 0) if matches else (0, 255, 255)),
            (self.message or "SPACE save  n skip  u undo  +/- radius  [ ] threshold  b bg  d diff  q quit", (160,) * 3),
        ]
        for i, (text, color) in enumerate(lines):
            cv2.putText(bar, text, (8, 24 + 28 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1, cv2.LINE_AA)
        return np.vstack([view, bar])


def draw_circle(image: np.ndarray, circle: Circle, color: tuple, scale: float, dashed: bool = False):
    """Circle and center cross on an image upscaled by ``scale``."""
    center = tuple(int(round(v)) for v in (circle.center + 0.5) * scale - 0.5)
    radius = int(round(circle.radius * scale))
    if dashed:
        for start in range(0, 360, 20):
            cv2.ellipse(image, center, (radius, radius), 0, start, start + 10, color, 2, cv2.LINE_AA)
    else:
        cv2.circle(image, center, radius, color, 1, cv2.LINE_AA)
    cv2.drawMarker(image, center, color, cv2.MARKER_CROSS, 10, 1)


class ReplayCamera:
    """Plays the images of a folder instead of a camera (to try the script without a sensor)."""

    def __init__(self, folder: Path, frames_per_image: int = 30):
        self.background = cv2.imread(str(folder / "background.png"))
        self.paths = sorted(p for p in folder.rglob("*.png") if p.name not in ("background.png", "preview.png"))
        if self.background is None or not self.paths:
            raise FileNotFoundError(f"{folder} needs background.png and further images.")
        self.frames_per_image = frames_per_image
        self.count = -1

    def get_background(self) -> np.ndarray:
        return self.background

    def get_image(self) -> np.ndarray:
        self.count += 1
        return cv2.imread(str(self.paths[(self.count // self.frames_per_image) % len(self.paths)]))

    def release(self):
        pass


def find_device(devices: dict[int, str]) -> int:
    """Index of the first video stream of a GelSight among the cameras listed by ``gelsight`` (Linux paths)."""
    matches = sorted(
        (path, index) for index, path in devices.items() if "gelsight" in path.lower() and path.endswith("index0")
    )
    if not matches:
        raise RuntimeError(f"No GelSight found, pass --camera_index. Cameras: {devices}")
    return matches[0][1]


class SensorCamera:
    """The GelSight camera, read with ``gsrobotics`` and returned as BGR images."""

    def __init__(self, config: dict, camera_index: int | None):
        from gelsight.gelsightmini import GelSightMini
        from gelsight.utilities.image_processing import crop_and_resize

        self.size = (config["camera_width"], config["camera_height"])
        self.border_fraction = config["border_fraction"]
        self.crop_and_resize = crop_and_resize
        self.sensor = GelSightMini(*self.size, border_fraction=self.border_fraction)
        if camera_index is None:
            camera_index = find_device(self.sensor.get_device_list())
        self.sensor.select_device(camera_index)
        # frames are read synchronously (no capture thread), so every image is new; the first ones can be black
        for _ in range(10):
            self.sensor.camera.read_frame()

    def get_image(self) -> np.ndarray:
        frame = self.sensor.camera.read_frame()
        return self.crop_and_resize(frame, target_size=self.size, border_fraction=self.border_fraction)

    def get_background(self, num_frames: int = 10) -> np.ndarray:
        # drop frames buffered before the key press
        time.sleep(0.5)
        for _ in range(5):
            self.get_image()
        frames = [self.get_image() for _ in range(num_frames)]
        return np.mean(frames, axis=0).round().astype(np.uint8)

    def release(self):
        self.sensor.stop()


def load_config(path: str | None) -> dict:
    """Camera settings of a ``gsrobotics`` config file, or its defaults."""
    if path is not None and not Path(path).is_file():
        raise FileNotFoundError(f"No config file {path}")
    from gelsight.config import GSConfig

    config = GSConfig(path).config
    return {key: getattr(config, key) for key in ("camera_width", "camera_height", "border_fraction")}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Guided collection of ball presses on a real sensor.")
    parser.add_argument("--calib_dir", type=str, required=True)
    parser.add_argument("--ball_diameter", type=float, required=True, help="in mm")
    parser.add_argument("--mm_per_pixel", type=float, required=True, help="of the images at the configured size")
    parser.add_argument("--config_path", type=str, help="gsrobotics config json (default: its built-in defaults)")
    parser.add_argument("--camera_index", type=int, help="index in gelsight's camera list (default: search GelSight)")
    parser.add_argument("--num_targets", type=int, default=60, help="samples to collect in this run")
    parser.add_argument("--depth_range_mm", type=float, nargs=2, default=[0.2, 1.2])
    parser.add_argument("--center_tolerance_px", type=float, default=12.0, help="when the target counts as reached")
    parser.add_argument("--radius_tolerance", type=float, default=0.15, help="relative")
    parser.add_argument("--threshold", type=float, default=12.0, help="initial contact detection threshold (8 bit)")
    parser.add_argument(
        "--auto_save", action="store_true", help="save when on target and still, without pressing SPACE"
    )
    parser.add_argument("--stable_frames", type=int, default=8, help="for --auto_save")
    parser.add_argument("--display_scale", type=int, default=3)
    parser.add_argument("--replay_dir", type=str, help="folder with background.png and images instead of the sensor")
    parser.add_argument("--seed", type=int, default=None)
    return parser.parse_args(argv)


def main():
    args = parse_args()
    root = Path(args.calib_dir)
    # replayed images need neither the camera settings nor gelsight
    config = {} if args.replay_dir else load_config(args.config_path)
    settings = config | {"mm_per_pixel": args.mm_per_pixel}
    sensor_file = root / "sensor.json"
    if sensor_file.is_file():
        previous = json.loads(sensor_file.read_text())
        changed = [key for key, value in settings.items() if key in previous and previous[key] != value]
        if changed:
            raise ValueError(f"{sensor_file} was created with other values of {changed}.")

    camera = ReplayCamera(Path(args.replay_dir)) if args.replay_dir else SensorCamera(config, args.camera_index)
    try:
        cv2.namedWindow(WINDOW)
        if (root / "catalog.csv").is_file():
            # all samples of a folder share one background
            print(f"[calib] adding to {root}, using its background.png ('b' is disabled)")
            background = cv2.imread(str(root / "background.png"))
        else:
            while True:
                frame = camera.get_image()
                view = cv2.resize(frame, None, fx=args.display_scale, fy=args.display_scale)
                text = "do not touch the sensor, SPACE takes the background"
                cv2.putText(view, text, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1, cv2.LINE_AA)
                cv2.imshow(WINDOW, view)
                key = cv2.waitKey(30) & 0xFF
                if key == ord("q"):
                    return
                if key == ord(" "):
                    break
            background = camera.get_background()
        session = Session(args, background)
        sensor_file.write_text(json.dumps(settings, indent=2))

        while True:
            session.update(camera.get_image())
            cv2.imshow(WINDOW, session.render())
            key = cv2.waitKey(30) & 0xFF
            if key == ord("q"):
                break
            if key == ord("b"):
                if (root / "catalog.csv").is_file():
                    session.message = "background is fixed once samples exist; use a new --calib_dir"
                else:
                    session.background = camera.get_background()
                    cv2.imwrite(str(root / "background.png"), session.background)
            else:
                session.handle_key(key)

        print(
            f"[calib] DONE: {len(session.saved)} samples added to {root.resolve()}\n"
            "[calib] train a model:\n"
            f"    python {Path(__file__).with_name('train_model.py')} --dataset_dir {root.resolve()}"
            f" --model_dir {root.resolve() / 'model'}"
        )
    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
