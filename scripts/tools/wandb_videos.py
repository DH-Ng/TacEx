"""Download the videos of a W&B run and combine them into one video, ordered by training step.

The source is either a W&B run path or a local directory, e.g. ``logs/<...>/videos/train``.
Videos of a run are stored in ``wandb_videos/RUN_ID`` and reused if present.
Combining requires ``ffmpeg``.

The step is taken from the file name: ``rl-video-step-<step>.mp4`` or ``clip_<index>.mp4``
(local recordings, the latter only has a clip index) or ``<key>_<step>_<hash>.mp4`` (W&B media). For W&B media this is the step the video was
logged at; rsl_rl logs the learning iteration.

Usage:
    python scripts/tools/wandb_videos.py ENTITY/PROJECT/RUN_ID [-o out.mp4] [--no-step]
    python scripts/tools/wandb_videos.py ENTITY/PROJECT/RUN_ID --no-combine
    python scripts/tools/wandb_videos.py path/to/videos

You can get ENTITY/PROJECT/RUN_ID with `copy -> run path` in the Wandb web ui.
"""

import argparse
import re
import subprocess
import tempfile
from pathlib import Path

VIDEO_SUFFIXES = (".mp4", ".gif", ".webm")
STEP_PATTERNS = (r"step-(\d+)$", r"_(\d+)_[0-9a-f]{8,}$", r"^clip_(\d+)$")


def download_videos(run_path: str, out_dir: Path | None = None, force: bool = False) -> Path:
    """Download the videos of a run and return the output directory.

    If the directory already contains videos, W&B is not contacted unless ``force`` is set,
    which fetches the files that are missing locally.
    """
    out_dir = out_dir or Path("wandb_videos") / run_path.rstrip("/").split("/")[-1]
    if not force and any(p.suffix.lower() in VIDEO_SUFFIXES and p.name != "combined.mp4" for p in out_dir.rglob("*")):
        print(f"Using local videos in: {out_dir} (pass --download to fetch missing ones)")
        return out_dir
    import wandb

    run = wandb.Api().run(run_path)
    files = [f for f in run.files() if f.name.lower().endswith(VIDEO_SUFFIXES)]
    if not files:
        raise SystemExit(f"No videos found in run '{run_path}'.")
    for i, file in enumerate(files, 1):
        print(f"[{i}/{len(files)}] {file.name}")
        file.download(root=str(out_dir), exist_ok=True)
    print(f"Videos saved to: {out_dir}")
    return out_dir


def parse_step(path: Path) -> int | None:
    for pattern in STEP_PATTERNS:
        if match := re.search(pattern, path.stem):
            return int(match.group(1))
    return None


def find_videos(video_dir: Path, exclude: Path) -> list[tuple[int, Path]]:
    """Return (step, path) pairs sorted by step."""
    videos = []
    for path in video_dir.rglob("*"):
        if path.suffix.lower() not in VIDEO_SUFFIXES or path.resolve() == exclude.resolve():
            continue
        step = parse_step(path)
        if step is None:
            print(f"Skipping (no step in file name): {path}")
            continue
        videos.append((step, path))
    return sorted(videos)


def probe(path: Path) -> tuple[int, int, str]:
    """Return width, height and frame rate of a video."""
    cmd = ["ffprobe", "-v", "error", "-select_streams", "v:0"]
    cmd += ["-show_entries", "stream=width,height,r_frame_rate", "-of", "csv=p=0", str(path)]
    width, height, fps = subprocess.check_output(cmd, text=True).strip().split(",")[:3]
    return int(width), int(height), fps


def combine(videos: list[tuple[int, Path]], output: Path, show_step: bool) -> None:
    # all clips are re-encoded to the size and frame rate of the last (most recent) video
    width, height, fps = probe(videos[-1][1])
    width, height = width + width % 2, height + height % 2
    with tempfile.TemporaryDirectory() as tmp:
        clips = []
        for i, (step, path) in enumerate(videos):
            print(f"[{i + 1}/{len(videos)}] step {step}: {path.name}")
            filters = [
                f"scale={width}:{height}:force_original_aspect_ratio=decrease",
                f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2",
                "setsar=1",
                f"fps={fps}",
            ]
            if show_step:
                filters.append(
                    f"drawtext=text='{'clip' if path.stem.startswith('clip_') else 'step'} {step}':x=10:y=10:fontsize={max(16, height // 20)}"
                    ":fontcolor=white:box=1:boxcolor=black@0.5:boxborderw=6"
                )
            clip = Path(tmp) / f"{i:06d}.mp4"
            cmd = ["ffmpeg", "-v", "error", "-i", str(path), "-vf", ",".join(filters), "-an"]
            cmd += ["-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", str(clip)]
            # a truncated or corrupt video should not abort the whole run
            if subprocess.run(cmd).returncode != 0:
                print(f"Skipping (ffmpeg failed): {path}")
                continue
            clips.append(clip)
        if not clips:
            raise SystemExit("No video could be encoded.")
        concat_list = Path(tmp) / "clips.txt"
        concat_list.write_text("".join(f"file '{clip}'\n" for clip in clips))
        output.parent.mkdir(parents=True, exist_ok=True)
        cmd = ["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(concat_list)]
        subprocess.run(cmd + ["-c", "copy", str(output)], check=True)
    print(f"Combined {len(clips)} videos into: {output}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download the videos of a W&B run and combine them, ordered by step.")
    parser.add_argument("source", help="W&B run path (ENTITY/PROJECT/RUN_ID) or local video directory")
    parser.add_argument("-o", "--output", type=Path, help="combined video, default: <video dir>/combined.mp4")
    parser.add_argument(
        "--step", action=argparse.BooleanOptionalAction, default=True, help="write the step onto the video"
    )
    parser.add_argument("--no-combine", action="store_true", help="only download the videos")
    parser.add_argument("--download", action="store_true", help="fetch missing videos even if some exist locally")
    args = parser.parse_args()

    video_dir = Path(args.source)
    if not video_dir.is_dir():
        video_dir = download_videos(args.source, force=args.download)
    if args.no_combine:
        return
    output = args.output or video_dir / "combined.mp4"
    videos = find_videos(video_dir, exclude=output)
    if not videos:
        raise SystemExit(f"No videos with a step in their file name found in '{video_dir}'.")
    combine(videos, output, args.step)


if __name__ == "__main__":
    main()
