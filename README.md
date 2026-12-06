# pose-angles

**Measure joint angles on any sports video: knee, elbow, hip, shoulder… with MediaPipe, in one command.**

<p align="center">
  <img src="assets/demos/axel-mirror-free-kick.gif" alt="Axel Mirror: a player's free kick side by side with a pro's, built on body angles" width="640"><br>
  <sub>What body angles make possible: <b>Axel Mirror</b>, your movement next to a pro's, frame by frame.</sub>
</p>

<p align="center">
  🎾⚽🏀 For the full analysis (your movement next to a pro's, frame by frame) and the community:
  <a href="https://axelai.net/?src=github"><b>Axel Sports AI</b></a>, free on
  <a href="https://apps.apple.com/app/id6738391148">iPhone</a> and
  <a href="https://play.google.com/store/apps/details?id=com.tennis.ai">Android</a>.
</p>

[![Tests](https://github.com/AxelSportsAI/pose-angles/actions/workflows/tests.yml/badge.svg)](https://github.com/AxelSportsAI/pose-angles/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Pose models give you 33 points on the body. What you usually want is the **angles**: how bent is the knee, how much does the trunk lean, are the shoulders level?
`pose-angles` turns landmarks into those angles, in a few lines, with the details done right:

- ✅ **No image distortion.** Normalised landmarks (0..1) are scaled by the image size, so angles stay true on 16:9 or portrait videos.
- ✅ **Honest about hidden joints.** A joint the camera cannot see returns `None`, never a made-up number.
- ✅ **Any input.** MediaPipe or ML Kit landmark objects, tuples, or numpy arrays.
- ✅ **Video ready.** Angles for every frame, plus smoothing that skips missing frames.
- ✅ **Tiny.** Pure Python + numpy. Tested.

## Install

```bash
pip install git+https://github.com/AxelSportsAI/pose-angles
```

## Quick start

```python
from pose_angles import joint_angles

# `person` = result.pose_landmarks[0] from MediaPipe's PoseLandmarker
angles = joint_angles(person, image_size=(width, height))

print(angles["right_knee"])   # 134.8  (180 = straight leg)
print(angles["trunk_lean"])   # 29.6   (0 = upright, + = leaning to the image's right)
```

## Measure a movement on a video

```bash
pip install "pose-angles[demo] @ git+https://github.com/AxelSportsAI/pose-angles"
python examples/angles_from_video.py my_serve.mp4 --start 1 --end 4 --gif
```

You get, next to your video:
- `my_serve_angles.mp4`: your video with the skeleton and the live angles,
- `my_serve_angles.csv`: every angle, frame by frame (open it in Excel or pandas),
- `my_serve_angles.gif`: a short GIF to share.

Choose the joints with `--joints right_elbow right_knee` (see the table below). For a single photo: `python examples/angles_from_image.py my_photo.jpg`.

> Film side-on for knees and elbows, with the whole body in the frame. Only film people who agree to it.

## What you get

| Name | Measured at | Points used | Meaning |
|---|---|---|---|
| `left_elbow`, `right_elbow` | elbow | shoulder · elbow · wrist | 180 = straight arm |
| `left_shoulder`, `right_shoulder` | shoulder | hip · shoulder · elbow | 0 = arm along the body, 180 = arm straight up |
| `left_wrist`, `right_wrist` | wrist | elbow · wrist · index finger | 180 = wrist in line with the forearm |
| `left_hip`, `right_hip` | hip | shoulder · hip · knee | 180 = body straight |
| `left_knee`, `right_knee` | knee | hip · knee · ankle | 180 = straight leg |
| `left_ankle`, `right_ankle` | ankle | knee · ankle · toes | about 90–110 standing |
| `trunk_lean` | — | mid-hips → mid-shoulders | vs. vertical; 0 = upright, + = toward the image's right |
| `shoulder_tilt`, `hip_tilt` | — | left ↔ right | vs. horizontal; 0 = level, + = the image-right side is higher |

All values are in degrees. Joint angles are 2D by default (the most stable from one camera); pass `use_z=True` to use MediaPipe's depth.

## Video

```python
from pose_angles import angles_over_time, smooth

# one landmark list per frame (None when nobody was found)
series = angles_over_time(frames, image_size=(width, height))
knee = smooth(series["right_knee"], window=5)
```

## Good to know

- **Camera angle matters.** A 2D angle is the angle *as seen by the camera*. Film side-on for knees and elbows, from the front for shoulder and hip tilt.
- **Left and right are the person's**, as in MediaPipe and ML Kit (not the image's).
- These are raw measurements. They do not judge technique: that depends on the sport, the movement and the athlete.

## Contributing

Ideas and help are very welcome, especially from people who know a sport well. Look for [`good first issue`](https://github.com/AxelSportsAI/pose-angles/labels/good%20first%20issue) or start a [Discussion](https://github.com/orgs/AxelSportsAI/discussions).

```bash
pip install -e ".[test]"
pytest
```

## About

Made by [Axel Sports AI](https://axelai.net/?src=github), the sports social network with an AI Companion, born in tennis, built for every sport.
Free on [iPhone](https://apps.apple.com/app/id6738391148) and [Android](https://play.google.com/store/apps/details?id=com.tennis.ai). Questions: hello@tennisai.net.

MIT licence.
