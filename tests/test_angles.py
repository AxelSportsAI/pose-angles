import math
from types import SimpleNamespace

import numpy as np
import pytest

from pose_angles import (
    angle_at,
    angles_over_time,
    joint_angles,
    lean_from_vertical,
    smooth,
    tilt_from_horizontal,
    to_array,
)
from pose_angles import landmarks as L


def standing_pose():
    """A simple upright person facing the camera, in pixels (y grows down)."""
    pts = np.zeros((33, 4))
    pts[:, 3] = 1.0
    coords = {
        L.LEFT_SHOULDER: (120, 100), L.RIGHT_SHOULDER: (80, 100),
        L.LEFT_ELBOW: (120, 150), L.RIGHT_ELBOW: (80, 150),
        L.LEFT_WRIST: (120, 200), L.RIGHT_WRIST: (80, 200),
        L.LEFT_INDEX: (120, 220), L.RIGHT_INDEX: (80, 220),
        L.LEFT_HIP: (115, 200), L.RIGHT_HIP: (85, 200),
        L.LEFT_KNEE: (115, 280), L.RIGHT_KNEE: (85, 280),
        L.LEFT_ANKLE: (115, 360), L.RIGHT_ANKLE: (85, 360),
        L.LEFT_FOOT_INDEX: (130, 365), L.RIGHT_FOOT_INDEX: (70, 365),
    }
    for i, (x, y) in coords.items():
        pts[i, 0], pts[i, 1] = x, y
    return pts


def test_right_angle_and_straight_line():
    assert angle_at((1, 0), (0, 0), (0, 1)) == pytest.approx(90)
    assert angle_at((-1, 0), (0, 0), (1, 0)) == pytest.approx(180)
    assert angle_at((1, 0, 0), (0, 0, 0), (0, 0, 1)) == pytest.approx(90)


def test_overlapping_points_give_none():
    assert angle_at((0, 0), (0, 0), (1, 1)) is None
    assert lean_from_vertical((5, 5), (5, 5)) is None
    assert tilt_from_horizontal((5, 5), (5, 5)) is None


def test_lean_and_tilt_signs():
    # top point up and to the right of the bottom point -> positive lean
    assert lean_from_vertical((0, 100), (100, 0)) == pytest.approx(45)
    assert lean_from_vertical((0, 100), (-100, 0)) == pytest.approx(-45)
    assert lean_from_vertical((0, 100), (0, 0)) == pytest.approx(0)
    # right-hand point higher in the image -> positive tilt, whatever the order
    assert tilt_from_horizontal((0, 10), (10, 0)) == pytest.approx(45)
    assert tilt_from_horizontal((10, 0), (0, 10)) == pytest.approx(45)
    assert tilt_from_horizontal((0, 0), (10, 0)) == pytest.approx(0)


def test_standing_pose():
    a = joint_angles(standing_pose())
    assert a["left_elbow"] == pytest.approx(180)
    assert a["right_elbow"] == pytest.approx(180)
    assert a["left_knee"] == pytest.approx(180)
    assert a["trunk_lean"] == pytest.approx(0)
    assert a["shoulder_tilt"] == pytest.approx(0)
    assert a["hip_tilt"] == pytest.approx(0)
    assert 0 < a["left_shoulder"] < 10  # arm hanging along the body


def test_bent_knee():
    pts = standing_pose()
    pts[L.LEFT_ANKLE, :2] = (195, 280)  # shin goes sideways: 90 degrees at the knee
    assert joint_angles(pts)["left_knee"] == pytest.approx(90)


def test_low_visibility_gives_none():
    pts = standing_pose()
    pts[L.RIGHT_WRIST, 3] = 0.2
    a = joint_angles(pts)
    assert a["right_elbow"] is None
    assert a["right_wrist"] is None
    assert a["left_elbow"] is not None
    assert joint_angles(pts, min_visibility=0.1)["right_elbow"] is not None


def test_image_size_removes_distortion():
    # 45 degrees in pixels on a 1920x1080 image
    px = standing_pose()
    px[L.LEFT_ANKLE, :2] = (115 + 80, 280 + 80)
    w, h = 1920.0, 1080.0
    norm = px.copy()
    norm[:, 0] /= w
    norm[:, 1] /= h
    assert joint_angles(norm, image_size=(w, h))["left_knee"] == pytest.approx(135)
    assert joint_angles(norm)["left_knee"] != pytest.approx(135, abs=1)  # unscaled is wrong


def test_input_formats_agree():
    pts = standing_pose()
    as_tuples = [tuple(p) for p in pts]
    as_xy = [tuple(p[:2]) for p in pts]
    as_objects = [SimpleNamespace(x=p[0], y=p[1], z=p[2], visibility=p[3]) for p in pts]
    ref = joint_angles(pts)
    for other in (as_tuples, as_xy, as_objects):
        got = joint_angles(other)
        for k, v in ref.items():
            assert got[k] == pytest.approx(v)


def test_to_array_defaults():
    arr = to_array([(1, 2)])
    assert arr.tolist() == [[1, 2, 0, 1]]
    arr = to_array([(0.5, 0.5, 0.1)], image_size=(100, 200))
    assert arr.tolist() == [[50, 100, 10, 1]]


def test_too_few_landmarks():
    with pytest.raises(ValueError):
        joint_angles(np.zeros((10, 2)))


def test_use_z():
    pts = standing_pose()
    pts[L.LEFT_WRIST, :3] = (120, 150, 50)  # forearm points straight at the camera
    assert joint_angles(pts, use_z=True)["left_elbow"] == pytest.approx(90)


def test_angles_over_time_and_smooth():
    frames = [standing_pose(), None, standing_pose()]
    series = angles_over_time(frames)
    assert series["left_knee"][0] == pytest.approx(180)
    assert series["left_knee"][1] is None
    assert len(series["left_knee"]) == 3
    # first frame missing
    series = angles_over_time([None, standing_pose()])
    assert series["left_knee"][0] is None and len(series["left_knee"]) == 2

    assert smooth([1, None, 3], window=3) == [1, 2, 3]
    assert smooth([None, None], window=3) == [None, None]
    assert smooth([10, 20, 30], window=1) == [10, 20, 30]
    with pytest.raises(ValueError):
        smooth([1], window=0)
    assert not math.isnan(smooth([1.0, 2.0])[0])
