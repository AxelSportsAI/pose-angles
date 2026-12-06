"""Measure joint angles on a sports video, frame by frame.

    pip install "pose-angles[demo]"
    python examples/angles_from_video.py my_serve.mp4
    python examples/angles_from_video.py my_shot.mp4 --joints right_elbow right_knee --start 1 --end 4 --gif

Writes, next to the video:
  * <name>_angles.mp4  the video with the skeleton and the live angles
  * <name>_angles.csv  one row per frame, one column per angle
  * <name>_angles.gif  a short animated GIF (with --gif)

The MediaPipe pose model (about 5 MB) is downloaded the first time.
"""

import argparse
import csv
import sys
import urllib.request
from pathlib import Path

import cv2
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.vision import PoseLandmarker, PoseLandmarkerOptions, RunningMode

from pose_angles import angles_over_time, smooth, landmarks as L

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_full/float16/latest/pose_landmarker_full.task"
)
MODEL_PATH = Path(__file__).with_name("pose_landmarker_full.task")

BONES = [
    (L.LEFT_SHOULDER, L.RIGHT_SHOULDER), (L.LEFT_HIP, L.RIGHT_HIP),
    (L.LEFT_SHOULDER, L.LEFT_HIP), (L.RIGHT_SHOULDER, L.RIGHT_HIP),
    (L.LEFT_SHOULDER, L.LEFT_ELBOW), (L.LEFT_ELBOW, L.LEFT_WRIST),
    (L.RIGHT_SHOULDER, L.RIGHT_ELBOW), (L.RIGHT_ELBOW, L.RIGHT_WRIST),
    (L.LEFT_HIP, L.LEFT_KNEE), (L.LEFT_KNEE, L.LEFT_ANKLE), (L.LEFT_ANKLE, L.LEFT_FOOT_INDEX),
    (L.RIGHT_HIP, L.RIGHT_KNEE), (L.RIGHT_KNEE, L.RIGHT_ANKLE), (L.RIGHT_ANKLE, L.RIGHT_FOOT_INDEX),
]
GREEN = (80, 220, 120)
WHITE = (255, 255, 255)
DARK = (20, 20, 20)


def detect(video_path: Path, start: float = 0.0, end: float = None):
    """Run MediaPipe on every frame between start and end (seconds).

    Returns frames (BGR), landmarks per frame, fps."""
    if not MODEL_PATH.exists():
        print("Downloading the MediaPipe pose model…")
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        sys.exit(f"Cannot read {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

    options = PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(MODEL_PATH)),
        running_mode=RunningMode.VIDEO,
    )
    frames, people = [], []
    with PoseLandmarker.create_from_options(options) as detector:
        index = 0
        while True:
            ok, bgr = cap.read()
            if not ok or (end is not None and index / fps > end):
                break
            if index / fps < start:
                index += 1
                continue
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            result = detector.detect_for_video(
                mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), int(index * 1000 / fps)
            )
            frames.append(bgr)
            people.append(result.pose_landmarks[0] if result.pose_landmarks else None)
            index += 1
    cap.release()
    return frames, people, fps


def draw(bgr, person, values, joints, width, height):
    """Skeleton, one label per joint and a panel with the current angles."""
    scale = max(0.6, max(width, height) / 1600)
    if person is not None:
        pts = [(int(p.x * width), int(p.y * height)) for p in person]
        for a, b in BONES:
            cv2.line(bgr, pts[a], pts[b], GREEN, 3, cv2.LINE_AA)
        for name in joints:
            value = values[name]
            if value is None:
                continue
            x, y = pts[L.JOINTS[name][1]]
            cv2.circle(bgr, (x, y), 8, WHITE, -1, cv2.LINE_AA)
            label = f"{value:.0f}"
            size = 1.2 * scale
            cv2.putText(bgr, label, (x + 12, y - 12), cv2.FONT_HERSHEY_SIMPLEX, size, DARK, int(7 * scale), cv2.LINE_AA)
            cv2.putText(bgr, label, (x + 12, y - 12), cv2.FONT_HERSHEY_SIMPLEX, size, WHITE, int(3 * scale), cv2.LINE_AA)

    line_h = int(40 * scale)  # one line of the panel
    cv2.rectangle(bgr, (0, 0), (int(360 * scale), line_h * len(joints) + int(16 * scale)), DARK, -1)
    for i, name in enumerate(joints):
        value = values[name]
        text = f"{name.replace('_', ' ')}: {'-' if value is None else f'{value:.0f} deg'}"
        cv2.putText(bgr, text, (int(12 * scale), line_h * (i + 1)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.8 * scale, WHITE, max(1, int(2 * scale)), cv2.LINE_AA)
    return bgr


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("video", type=Path)
    parser.add_argument("--joints", nargs="+", default=["right_elbow", "right_knee", "left_knee"],
                        choices=sorted(L.JOINTS), help="joints to show on the video")
    parser.add_argument("--smooth", type=int, default=5, help="smoothing window in frames (1 = none)")
    parser.add_argument("--start", type=float, default=0.0, help="start time in seconds")
    parser.add_argument("--end", type=float, default=None, help="end time in seconds")
    parser.add_argument("--gif", action="store_true", help="also save an animated GIF")
    parser.add_argument("--gif-width", type=int, default=360, help="GIF width in pixels")
    args = parser.parse_args()

    frames, people, fps = detect(args.video, args.start, args.end)
    if not frames:
        sys.exit("The video has no frames.")
    height, width = frames[0].shape[:2]
    found = sum(p is not None for p in people)
    print(f"{len(frames)} frames, person found on {found}")

    series = angles_over_time(people, image_size=(width, height))
    if not series:
        sys.exit("No person found in the video.")
    if args.smooth > 1:
        series = {name: smooth(values, args.smooth) for name, values in series.items()}

    stem = args.video.with_name(args.video.stem + "_angles")
    names = sorted(series)
    with open(f"{stem}.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["frame", "time_s"] + names)
        first = int(round(args.start * fps))
        for i in range(len(frames)):
            writer.writerow([first + i, round((first + i) / fps, 3)] + [
                "" if series[n][i] is None else round(series[n][i], 1) for n in names
            ])

    writer = cv2.VideoWriter(f"{stem}.mp4", cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    gif_frames = []
    step = max(1, round(fps / 10))  # about 10 images per second in the GIF
    for i, (bgr, person) in enumerate(zip(frames, people)):
        values = {n: series.get(n, [None] * len(frames))[i] for n in args.joints}
        out = draw(bgr, person, values, args.joints, width, height)
        writer.write(out)
        if args.gif and i % step == 0:
            w = args.gif_width
            small = cv2.resize(out, (w, int(w * height / width)), interpolation=cv2.INTER_AREA)
            gif_frames.append(cv2.cvtColor(small, cv2.COLOR_BGR2RGB))
    writer.release()

    for name in args.joints:
        values = [v for v in series.get(name, []) if v is not None]
        if values:
            print(f"{name:13s} min {min(values):6.1f}°  max {max(values):6.1f}°")
    print(f"Saved {stem}.mp4 and {stem}.csv")

    if args.gif:
        from PIL import Image

        images = [Image.fromarray(f).convert("P", palette=Image.Palette.ADAPTIVE, colors=96) for f in gif_frames]
        images[0].save(f"{stem}.gif", save_all=True, append_images=images[1:],
                       duration=int(1000 * step / fps), loop=0, optimize=True)
        print(f"Saved {stem}.gif")


if __name__ == "__main__":
    main()
