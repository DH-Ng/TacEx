"""Detects the marker positions in a real tactile image of a marker gel.

Take an image without contact, cropped and resized like the images used on the real sensor (e.g. 320x240 from
gsrobotics). The result is a JSON file for the GelSight sensor config, used by the marker based simulation approaches::

    python scripts/tools/detect_marker_positions.py markers.png --rows 7 --cols 9

    sensor_cfg.marker_cfg.positions = "path/to/markers_positions.json"

The sensor cfg also takes the image itself (detected with the default ``--darkness``); this script is for checking
the result and for images which need another threshold.

A second image with the detected markers and their indices is written next to it: check it. The positions are ordered
row by row, from the top left to the bottom right.

Needs only numpy and OpenCV (no simulator).
"""

import argparse
import importlib.util
import json
import numpy as np
from pathlib import Path

import cv2

# loaded by path: importing the tacex package would need Isaac Lab
MODULE = Path(__file__).parents[2] / "source" / "tacex" / "tacex" / "utils" / "marker_detection.py"
spec = importlib.util.spec_from_file_location("marker_detection", MODULE)
marker_detection = importlib.util.module_from_spec(spec)
spec.loader.exec_module(marker_detection)
detect_markers = marker_detection.detect_markers


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("image", type=Path, help="Tactile image without contact.")
    parser.add_argument("--output", type=Path, help="JSON file. Default: <image name>_positions.json")
    parser.add_argument("--darkness", type=float, default=0.75, help="Marker threshold relative to the surroundings.")
    parser.add_argument("--rows", type=int, help="Expected marker rows (checked together with --cols).")
    parser.add_argument("--cols", type=int, help="Expected marker columns.")
    parser.add_argument("--fit", action="store_true", help="Also fit size and color of the dots (needs scipy).")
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

    if args.fit:
        values = marker_detection.fit_marker_appearance(image, positions)
        print("Dot appearance, for sensor_cfg.marker_cfg.image:")
        for name, value in values.items():
            print(f"    {name} = {value}")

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
