"""Joint and segment angles from body landmarks.

Coordinates follow the image convention used by MediaPipe and ML Kit:
x grows to the right, y grows DOWN. Normalised landmarks (0..1) must be
scaled by the image size before measuring angles, otherwise a non-square
image distorts every angle. Pass ``image_size=(width, height)`` for that.
"""

from __future__ import annotations

import math
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from . import landmarks as L

Angle = Optional[float]


def to_array(points, image_size: Optional[Tuple[float, float]] = None) -> np.ndarray:
    """Turn landmarks into an array of shape (N, 4): x, y, z, visibility.

    ``points`` can be:
      * a sequence of objects with ``.x``, ``.y`` and optionally ``.z``,
        ``.visibility`` (MediaPipe / ML Kit landmark objects),
      * a sequence of tuples ``(x, y)``, ``(x, y, z)`` or ``(x, y, z, visibility)``,
      * a numpy array of shape (N, 2), (N, 3) or (N, 4).

    Missing z is 0 and missing visibility is 1. If ``image_size`` is given,
    x and z are multiplied by the width and y by the height (MediaPipe's z
    uses roughly the same scale as x).
    """
    if isinstance(points, np.ndarray):
        arr = np.asarray(points, dtype=float)
        if arr.ndim != 2 or arr.shape[1] not in (2, 3, 4):
            raise ValueError("array must have shape (N, 2), (N, 3) or (N, 4)")
    else:
        rows = []
        for p in points:
            if hasattr(p, "x") and hasattr(p, "y"):
                vis = getattr(p, "visibility", None)
                rows.append((p.x, p.y, getattr(p, "z", 0.0) or 0.0, 1.0 if vis is None else vis))
            else:
                t = tuple(float(v) for v in p)
                if len(t) not in (2, 3, 4):
                    raise ValueError("each point needs 2, 3 or 4 values")
                rows.append(t + (0.0, 1.0)[len(t) - 2:])
        arr = np.asarray(rows, dtype=float).reshape(-1, 4)

    out = np.zeros((arr.shape[0], 4))
    out[:, 3] = 1.0
    out[:, : arr.shape[1]] = arr
    if image_size is not None:
        w, h = image_size
        out[:, 0] *= w
        out[:, 1] *= h
        out[:, 2] *= w
    return out


def angle_at(a: Sequence[float], b: Sequence[float], c: Sequence[float]) -> Angle:
    """Angle ABC at point ``b``, in degrees (0..180). Works in 2D or 3D.

    Returns None when ``a`` or ``c`` is at the same place as ``b``.
    """
    a, b, c = (np.asarray(p, dtype=float) for p in (a, b, c))
    v1, v2 = a - b, c - b
    n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
    if n1 < 1e-9 or n2 < 1e-9:
        return None
    cos = float(np.dot(v1, v2) / (n1 * n2))
    return math.degrees(math.acos(max(-1.0, min(1.0, cos))))


def lean_from_vertical(bottom: Sequence[float], top: Sequence[float]) -> Angle:
    """Signed angle (degrees) between the segment bottom→top and the upward vertical, in 2D.

    0 means perfectly upright. Positive means the top point is to the RIGHT of
    the bottom point in the image, negative means to the left. Range -180..180.
    """
    dx = float(top[0]) - float(bottom[0])
    dy = float(bottom[1]) - float(top[1])  # image y grows down: up is positive here
    if abs(dx) < 1e-9 and abs(dy) < 1e-9:
        return None
    return math.degrees(math.atan2(dx, dy))


def tilt_from_horizontal(p: Sequence[float], q: Sequence[float]) -> Angle:
    """Signed tilt (degrees) of the line through ``p`` and ``q`` against the horizontal, in 2D.

    The points are taken from left to right in the image. 0 means level.
    Positive means the right-hand point is HIGHER in the image. Range -90..90.
    """
    (x1, y1), (x2, y2) = sorted([(float(p[0]), float(p[1])), (float(q[0]), float(q[1]))])
    dx, dy = x2 - x1, y1 - y2
    if abs(dx) < 1e-9 and abs(dy) < 1e-9:
        return None
    return math.degrees(math.atan2(dy, dx))


def _visible(arr: np.ndarray, idx: Iterable[int], min_visibility: float) -> bool:
    return all(arr[i, 3] >= min_visibility for i in idx)


def joint_angles(
    points,
    image_size: Optional[Tuple[float, float]] = None,
    min_visibility: float = 0.5,
    use_z: bool = False,
) -> Dict[str, Angle]:
    """Every joint and segment angle for one frame of 33 landmarks.

    Returns a dict of angles in degrees. A value is None when a landmark it
    needs is less visible than ``min_visibility`` (or the points overlap).

    Joint angles (0..180, 180 = straight): left/right elbow, shoulder, wrist,
    hip, knee, ankle. See ``pose_angles.landmarks.JOINTS``.

    Segment angles (2D only):
      * ``trunk_lean``: mid-hips → mid-shoulders against the vertical,
      * ``shoulder_tilt`` and ``hip_tilt``: shoulder line and hip line against the horizontal.

    ``use_z=True`` measures joint angles in 3D with the landmark z. Depth from
    a single camera is noisy, so 2D (the default) is usually more stable.
    """
    arr = to_array(points, image_size)
    if arr.shape[0] < L.NUM_LANDMARKS:
        raise ValueError(f"expected {L.NUM_LANDMARKS} landmarks, got {arr.shape[0]}")
    dims = 3 if use_z else 2
    out: Dict[str, Angle] = {}

    for name, (i, j, k) in L.JOINTS.items():
        out[name] = (
            angle_at(arr[i, :dims], arr[j, :dims], arr[k, :dims])
            if _visible(arr, (i, j, k), min_visibility)
            else None
        )

    torso = (L.LEFT_SHOULDER, L.RIGHT_SHOULDER, L.LEFT_HIP, L.RIGHT_HIP)
    if _visible(arr, torso, min_visibility):
        mid_sh = (arr[L.LEFT_SHOULDER, :2] + arr[L.RIGHT_SHOULDER, :2]) / 2
        mid_hip = (arr[L.LEFT_HIP, :2] + arr[L.RIGHT_HIP, :2]) / 2
        out["trunk_lean"] = lean_from_vertical(mid_hip, mid_sh)
    else:
        out["trunk_lean"] = None

    for name, (i, j) in {
        "shoulder_tilt": (L.LEFT_SHOULDER, L.RIGHT_SHOULDER),
        "hip_tilt": (L.LEFT_HIP, L.RIGHT_HIP),
    }.items():
        out[name] = tilt_from_horizontal(arr[i, :2], arr[j, :2]) if _visible(arr, (i, j), min_visibility) else None

    return out


def angles_over_time(frames, **kwargs) -> Dict[str, List[Angle]]:
    """``joint_angles`` for every frame of a video. Returns one list per angle.

    A frame can be None (no person found): every angle is then None for that frame.
    Keyword arguments are passed to ``joint_angles``.
    """
    series: Dict[str, List[Angle]] = {}
    count = 0
    for frame in frames:
        values = joint_angles(frame, **kwargs) if frame is not None else {}
        for name in set(series) | set(values):
            series.setdefault(name, [None] * count).append(values.get(name))
        count += 1
    return series


def smooth(values: Sequence[Angle], window: int = 5) -> List[Angle]:
    """Centred moving average that skips missing values (None).

    A frame stays None when it has no value in its window. ``window`` should be odd.
    """
    if window < 1:
        raise ValueError("window must be at least 1")
    half = window // 2
    out: List[Angle] = []
    for i in range(len(values)):
        near = [v for v in values[max(0, i - half): i + half + 1] if v is not None]
        out.append(sum(near) / len(near) if near else None)
    return out
