"""
view.py

Pixels to directions and points on the court, for a camera that hangs level and
can be anywhere. Directions are (azimuth, elevation) in degrees, see config.py.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

from .config import ViewConfig

BALL_R = 0.12


@dataclass
class Pose:
    eye: np.ndarray
    pan: float
    tilt: float


def direction(eye, p) -> Tuple[float, float, float]:
    """Azimuth, elevation and distance of the point p."""
    d = np.asarray(p, float) - eye
    flat = math.hypot(d[0], d[1])
    return math.degrees(math.atan2(d[0], d[1])), math.degrees(math.atan2(d[2], flat)), math.hypot(flat, d[2])


def ray(az: float, el: float) -> np.ndarray:
    a, e = math.radians(az), math.radians(el)
    return np.array([math.sin(a) * math.cos(e), math.cos(a) * math.cos(e), math.sin(e)])


def floor(eye, az: float, el: float, z: float = 0.0) -> Optional[np.ndarray]:
    """Where that line of sight comes down to height z. None if it doesn't within 60 m."""
    r = ray(az, el)
    if r[2] > -(eye[2] - z) / 60:
        return None
    return eye + r * ((z - eye[2]) / r[2])


class View:
    def __init__(self, cfg: ViewConfig):
        self.w, self.h = cfg.size
        self.f = self.w / 2 / math.tan(math.radians(cfg.hfov_deg / 2))
        self.half_w, self.half_h = cfg.hfov_deg / 2, math.degrees(math.atan(self.h / 2 / self.f))

    def direction(self, u: float, v: float, pan: float, tilt: float) -> Tuple[float, float]:
        t = math.radians(tilt)
        x, y = u - self.w / 2, v - self.h / 2
        down, ahead = y * math.cos(t) + self.f * math.sin(t), -y * math.sin(t) + self.f * math.cos(t)
        return pan + math.degrees(math.atan2(x, ahead)), -math.degrees(math.atan2(down, math.hypot(x, ahead)))

    def pixel(self, az: float, el: float, pan: float, tilt: float) -> Tuple[float, float]:
        a, e, t = math.radians(az - pan), math.radians(el), math.radians(tilt)
        x, down, ahead = math.sin(a) * math.cos(e), -math.sin(e), math.cos(a) * math.cos(e)
        y, z = down * math.cos(t) - ahead * math.sin(t), down * math.sin(t) + ahead * math.cos(t)
        if z <= 1e-6:
            return math.copysign(1e6, x), 1e6
        return self.w / 2 + self.f * x / z, self.h / 2 + self.f * y / z

    def share(self, az: float, el: float, pan: float, tilt: float) -> Tuple[float, float]:
        """Place in the picture: 0, 0 is the middle, 1 the right or lower edge."""
        u, v = self.pixel(az, el, pan, tilt)
        return 2 * u / self.w - 1, 2 * v / self.h - 1

    def inside(self, u: float, v: float) -> bool:
        return 0 <= u < self.w and 0 <= v < self.h

    def ball_distance(self, u: float, v: float, r: float) -> float:
        """From the ball's size in the picture."""
        return BALL_R * math.sqrt(self.f ** 2 + (u - self.w / 2) ** 2 + (v - self.h / 2) ** 2) / max(r, 0.5)
