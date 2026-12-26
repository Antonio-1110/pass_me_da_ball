"""
view.py

Pixels to directions and back, for a camera that turns about an upright axis
and may look down a little. A direction is (azimuth, elevation) in degrees,
azimuth + to the right, measured from where the camera points at pan 0.
"""

from __future__ import annotations

import math
from typing import Tuple

import cv2
import numpy as np

from .config import ViewConfig


class View:
    def __init__(self, cfg: ViewConfig):
        self.w, self.h = cfg.size
        self.half_deg = cfg.hfov_deg / 2
        self.f = self.w / 2 / math.tan(math.radians(self.half_deg))
        t = math.radians(cfg.tilt_deg)
        # camera (right, down, ahead) to level (right, down, ahead)
        self.R = np.array([[1, 0, 0],
                           [0, math.cos(t), math.sin(t)],
                           [0, -math.sin(t), math.cos(t)]])

    def direction(self, u: float, v: float, pan: float) -> Tuple[float, float]:
        x, y, z = self.R @ (u - self.w / 2, v - self.h / 2, self.f)
        return pan + math.degrees(math.atan2(x, z)), -math.degrees(math.atan2(y, math.hypot(x, z)))

    def pixel(self, az: float, el: float, pan: float) -> Tuple[float, float]:
        a, e = math.radians(az - pan), math.radians(el)
        x, y, z = self.R.T @ (math.sin(a) * math.cos(e), -math.sin(e), math.cos(a) * math.cos(e))
        if z <= 1e-6:
            return math.copysign(1e6, x), 1e6
        return self.w / 2 + self.f * x / z, self.h / 2 + self.f * y / z

    def cut(self, wide: np.ndarray, wide_hfov_deg: float, pan: float) -> np.ndarray:
        """What this camera would see, cut out of a wide picture from a level camera that stands still."""
        h, w = wide.shape[:2]
        fw = w / 2 / math.tan(math.radians(wide_hfov_deg / 2))
        a = math.radians(pan)
        turn = np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]])
        K = np.array([[fw, 0, w / 2], [0, fw, h / 2], [0, 0, 1]])
        back = np.array([[1, 0, -self.w / 2], [0, 1, -self.h / 2], [0, 0, self.f]])
        return cv2.warpPerspective(wide, K @ turn @ self.R @ back, (self.w, self.h),
                                   flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
