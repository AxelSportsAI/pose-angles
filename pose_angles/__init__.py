"""pose-angles: joint and segment angles from MediaPipe / ML Kit body landmarks."""

from .angles import (
    angle_at,
    angles_over_time,
    joint_angles,
    lean_from_vertical,
    smooth,
    tilt_from_horizontal,
    to_array,
)
from . import landmarks

__all__ = [
    "angle_at",
    "angles_over_time",
    "joint_angles",
    "lean_from_vertical",
    "smooth",
    "tilt_from_horizontal",
    "to_array",
    "landmarks",
]
__version__ = "0.1.0"
