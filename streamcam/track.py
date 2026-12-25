"""
track.py

Which of the things that look like a ball is the game ball, and where is it?

Every candidate gets its own track in world directions, so the camera's own
turning does not matter. The game ball is the track that keeps being found
and moves. A ball that lies still is a spare one next to the court.
"""

from __future__ import annotations

import math
from collections import deque
from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np

from .config import TrackConfig


class Track:
    def __init__(self, cfg: TrackConfig, t: float, az: float, el: float, r: float):
        self.c = cfg
        self.x = np.array([[az, el], [0.0, 0.0]])     # direction, its speed
        self.P = np.diag([cfg.noise_deg ** 2, 40.0 ** 2])
        self.r, self.t, self.seen, self.n = r, t, t, 1
        self.path = deque([(t, az, el)])              # last 2 s
        self.looks = 1                                # pictures that could have shown it ...
        self.missed = 0                               # ... and didn't, in a row
        self.spare = False                            # lies next to the court

    def at(self, t: float) -> Tuple[float, float, float]:
        """Azimuth, elevation, azimuth speed. Goes on for coast_s after it was last seen, then waits."""
        dt = min(t - self.t, self.c.coast_s)
        speed = self.x[1, 0] if t - self.seen <= self.c.coast_s else 0.0
        return self.x[0, 0] + self.x[1, 0] * dt, self.x[0, 1] + self.x[1, 1] * dt, speed

    def fits(self, t: float, az: float, el: float, r: float) -> Optional[float]:
        a, e, _ = self.at(t)
        d = math.hypot(az - a, el - e)
        dt = t - self.t
        if self.n == 1:
            gate = 1.0 + self.c.new_gate_dps * dt
        else:
            q = self.c.accel_dps2 * dt * dt / 2
            gate = 1.0 + 3 * math.sqrt(self.P[0, 0] + 2 * self.P[0, 1] * dt + self.P[1, 1] * dt * dt + q * q)
        gate = min(gate, self.c.max_gate_deg)
        ratio = max(r, self.r) / max(min(r, self.r), 1e-6)
        return d if d <= gate and ratio <= self.c.size_ratio else None

    def update(self, t: float, az: float, el: float, r: float) -> None:
        dt = max(t - self.t, 1e-3)
        F = np.array([[1, dt], [0, 1]])
        q = self.c.accel_dps2 ** 2
        P = F @ self.P @ F.T + q * np.array([[dt ** 4 / 4, dt ** 3 / 2], [dt ** 3 / 2, dt ** 2]])
        x = F @ self.x
        K = P[:, 0] / (P[0, 0] + self.c.noise_deg ** 2)
        self.x = x + np.outer(K, np.array([az, el]) - x[0])
        self.x[1] = np.clip(self.x[1], -self.c.max_dps, self.c.max_dps)
        self.P = P - np.outer(K, P[0])
        self.r += 0.3 * (r - self.r)
        self.t = self.seen = t
        self.n += 1
        self.missed = 0
        self.path.append((t, az, el))
        while t - self.path[0][0] > 2.0:
            self.path.popleft()

    def _spread(self) -> float:
        return float(np.ptp(np.array(self.path)[:, 1:], axis=0).max())

    def still(self, for_s: float) -> bool:
        return (len(self.path) >= 4 and self.path[-1][0] - self.path[0][0] >= 0.9 * for_s
                and self._spread() < self.c.still_deg)

    @property
    def confirmed(self) -> bool:
        """Found often enough, and it moves."""
        if self.n < self.c.confirm or self.n < 0.5 * self.looks:
            return False
        return self._spread() > self.c.moved_deg


class BallPicker:
    def __init__(self, cfg: TrackConfig):
        self.c = cfg
        self.tracks: List[Track] = []
        self.ball: Optional[Track] = None

    def observe(self, t: float, finds: Sequence[Tuple[float, float, float]],
                looked: Callable[[float, float], bool]) -> Optional[Track]:
        """
        finds: (azimuth, elevation, size) of everything that looks like a ball.
        looked(az, el): was that direction searched in this picture?
        """
        used, updated = set(), set()
        # Balls that lie still first: the game ball must not get stuck on one it flies past.
        for k in self.tracks:
            if k.still(self.c.ball_still_s if k is self.ball else self.c.still_s):
                k.spare = True
        for k in filter(lambda k: k.spare, self.tracks):
            near = [(math.hypot(f[0] - k.x[0, 0], f[1] - k.x[0, 1]), j) for j, f in enumerate(finds) if j not in used]
            if near and min(near)[0] < 1.5 * self.c.still_deg:
                k.update(t, *finds[min(near)[1]])
                used.add(min(near)[1])
        moving = [k for k in self.tracks if not k.spare]
        pairs = [(k is not self.ball, d, i, j) for i, k in enumerate(moving) for j, f in enumerate(finds)
                 if j not in used and (d := k.fits(t, *f)) is not None]
        for _, _, i, j in sorted(pairs):              # the game ball chooses first
            if i not in updated and j not in used:
                moving[i].update(t, *finds[j])
                updated.add(i)
                used.add(j)
        for k in self.tracks:
            seen = looked(*k.at(t)[:2])
            k.looks += seen
            k.missed += seen and k.seen < t
        self.tracks = [k for k in self.tracks if (k.missed < self.c.spare_misses and t - k.seen < self.c.remember_s
                                                  if k.spare else t - k.seen <= self.c.lost_s)]
        self.tracks += [Track(self.c, t, *f) for j, f in enumerate(finds) if j not in used]

        b = self.ball
        if b is not None and (b.spare or b not in self.tracks):
            b = None
        if b is None or t - b.seen > self.c.switch_s:
            others = [k for k in self.tracks if k.confirmed and not k.spare and k is not b and t - k.seen <= self.c.switch_s]
            if others:
                b = max(others, key=lambda k: len(k.path))
        self.ball = b
        return b
