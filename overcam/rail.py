"""
rail.py

The one way the camera ever goes: through three fixed stations, as if it hung
on a rail. A place on it is a number s: 1 is the station of the right half, 0
the one at half court, -1 the one of the left half. The camera turns quicker than it flies, so it has two
such numbers: one for where it hangs and one for where it looks. Every flight
between two stations is the same.
"""

from __future__ import annotations

import numpy as np

from .config import DirectorConfig, GimbalConfig, RigConfig
from .view import direction


class Rail:
    def __init__(self, c: DirectorConfig, court_length: float, rig: RigConfig, gimbal: GimbalConfig):
        (eye, aim), (mid, mid_aim) = c.stations()
        eye, mid = np.array(eye, float), np.array(mid, float)
        if abs(mid[0] - court_length / 2) > 1e-6 or abs(mid_aim[0] - mid[0]) > 1e-6:
            raise ValueError("the station at half court has to hang on the half court line and look along it")
        if mid_aim[1] - mid[1] < 2:
            raise ValueError("the station at half court has to look across the court, not down at a point under it")
        az, el, _ = direction(eye, aim)
        self.pan, self.tilt, self.mid_tilt = az, -el, -direction(mid, mid_aim)[1]
        if abs(az) > gimbal.max_pan:
            raise ValueError("the gimbal can't pan that far")
        self.mid, self.along = mid, np.array([eye[0] - mid[0], 0.0, 0.0])
        self.bend = np.array([0.0, eye[1] - mid[1], eye[2] - mid[2]])
        # The highest speeds at which camera and gimbal are nowhere asked for too much.
        s = np.linspace(-1, 1, 201)
        slope = np.linalg.norm([self._slope(q) for q in s], axis=1).max()
        turn = np.linalg.norm([self._turn(q) for q in s], axis=1).max()
        curve = np.linalg.norm(2 * self.bend)
        self.speed = rig.max_speed / max(slope, 1e-6)
        if curve > 0:                                 # keep half of the acceleration for speeding up and slowing down
            self.speed = min(self.speed, (0.5 * rig.max_accel / curve) ** 0.5)
        self.accel = (rig.max_accel - curve * self.speed ** 2) / max(slope, 1e-6)
        self.turn_speed, self.turn_accel = c.turn_speed / max(turn, 1e-6), c.turn_accel / max(turn, 1e-6)

    def eye(self, s: float) -> np.ndarray:
        return self.mid + self.along * s + self.bend * s * s

    def look(self, s: float) -> np.ndarray:
        """Pan and tilt."""
        return np.array([self.pan * s, self.mid_tilt + (self.tilt - self.mid_tilt) * s * s])

    def _slope(self, s: float) -> np.ndarray:
        return self.along + 2 * self.bend * s

    def _turn(self, s: float) -> np.ndarray:
        return np.array([self.pan, 2 * (self.tilt - self.mid_tilt) * s])

    def flight(self, s: float, ds: float, dds: float):
        """Speed and acceleration of the camera when s changes that fast."""
        return self._slope(s) * ds, self._slope(s) * dds + 2 * self.bend * ds * ds

    def nearest(self, p) -> float:
        s = np.linspace(-1, 1, 401)
        return float(s[np.argmin([np.linalg.norm(self.eye(q) - p) for q in s])])
