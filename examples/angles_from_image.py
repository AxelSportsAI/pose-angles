"""Find a person in a photo with MediaPipe, print their joint angles and save an annotated copy.

    pip install "pose-angles[demo]"
    python examples/angles_from_image.py my_photo.jpg

The MediaPipe pose model (about 5 MB) is downloaded the first time.
"""

import sys
import urllib.request
from pathlib import Path

import cv2
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.vision import PoseLandmarker, PoseLandmarkerOptions

from pose_angles import joint_angles, landmarks as L

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_lite/float16/latest/pose_landmarker_lite.task"
)
MODEL_PATH = Path(__file__).with_name("pose_landmarker_lite.task")

# Where to write each joint angle on the picture (the joint's vertex).
LABEL_AT = {name: vertex for name, (_, vertex, _) in L.JOINTS.items()}


def main(image_path: str) -> None:
    if not MODEL_PATH.exists():
        print("Downloading the MediaPipe pose model…")
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)

    bgr = cv2.imread(image_path)
    if bgr is None:
        sys.exit(f"Cannot read {image_path}")
    height, width = bgr.shape[:2]
    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))

    options = PoseLandmarkerOptions(base_options=BaseOptions(model_asset_path=str(MODEL_PATH)))
    with PoseLandmarker.create_from_options(options) as detector:
        result = detector.detect(image)
    if not result.pose_landmarks:
        sys.exit("No person found in the picture.")

    person = result.pose_landmarks[0]
    angles = joint_angles(person, image_size=(width, height))

    for name, value in angles.items():
        print(f"{name:15s} {'-' if value is None else f'{value:6.1f}°'}")

    for name, idx in LABEL_AT.items():
        value = angles[name]
        if value is None:
            continue
        x, y = int(person[idx].x * width), int(person[idx].y * height)
        cv2.circle(bgr, (x, y), 5, (80, 220, 120), -1)
        cv2.putText(bgr, f"{value:.0f}", (x + 8, y - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    out = Path(image_path).with_name(Path(image_path).stem + "_angles.jpg")
    cv2.imwrite(str(out), bgr)
    print(f"Saved {out}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("Usage: python examples/angles_from_image.py <photo>")
    main(sys.argv[1])
