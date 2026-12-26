"""
odometry.py

Where the robot is, from its wheel encoders and gyro.

The tracker needs the pose at the moment a frame was CAPTURED, which is some
tens of milliseconds ago by the time the frame arrives, so a short history is
kept. Heading comes from the gyro only: wheels scrub when a robot turns.

The estimate drifts, up to half a metre on one long drive. The ball is measured
in the same drifting frame, but the boundary and benches are not. locate.py
corrects it with the court lines; call reset() whenever the true pose is known,
e.g. from the AprilTag at the dock.
"""

from __future__ import annotations

import math
from collections import deque
from typing import Tuple

import numpy as np

Pose = Tuple[float, float, float]


class Odometry:
    def __init__(self, pose: Pose, keep_s: float = 1.0):
        self.keep_s = keep_s
        self.reset(pose)

    def reset(self, pose: Pose) -> None:
        self.pose = tuple(float(q) for q in pose)
        self.speed = 0.0
        self._last = None
        self._hist: deque = deque()

    @property
    def time(self) -> float:
        """Time of the newest reading."""
        return self._last[0] if self._last else -math.inf

    def update(self, t: float, travelled: float, yaw: float) -> None:
        """
        t: when it was measured (s, same clock as the frames).
        travelled: mean of the left and right wheel distance since power-up (m).
        yaw: gyro heading since power-up (rad, + is left). Not wrapped.
        """
        x, y, th = self.pose
        if self._last is not None:
            t0, s0, yaw0 = self._last
            if t <= t0:
                return
            ds, dth = travelled - s0, yaw - yaw0
            mid = th + dth / 2
            self.pose = (x + ds * math.cos(mid), y + ds * math.sin(mid), th + dth)
            self.speed = ds / (t - t0)
        self._last = (t, travelled, yaw)
        self._hist.append((t, *self.pose, travelled, yaw))
        while t - self._hist[0][0] > self.keep_s:
            self._hist.popleft()

    def raw_at(self, t: float) -> Tuple[float, float]:
        """The readings (travelled, yaw) at time t."""
        if not self._hist:
            return 0.0, 0.0
        h = np.array(self._hist)
        return tuple(float(np.interp(t, h[:, 0], h[:, i])) for i in (4, 5))

    def move(self, t: float, pose: Pose) -> None:
        """The robot was at this pose at time t: shift everything since then along with it."""
        x0, y0, th0 = self.at(t)
        turn = pose[2] - th0
        c, s = math.cos(turn), math.sin(turn)

        def shift(x, y, th):
            dx, dy = x - x0, y - y0
            return pose[0] + c * dx - s * dy, pose[1] + s * dx + c * dy, th + turn

        self.pose = shift(*self.pose)
        self._hist = deque((q[0], *shift(*q[1:4]), *q[4:]) for q in self._hist)

    def at(self, t: float) -> Pose:
        """Pose at time t; the nearest known one outside the history."""
        if not self._hist:
            return self.pose
        h = np.array(self._hist)
        return tuple(float(np.interp(t, h[:, 0], h[:, i])) for i in (1, 2, 3))
