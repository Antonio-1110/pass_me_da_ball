"""
fetch.py

One ball, from the shot until it is in the pocket: track it, plan, drive, and
if it gets away or out of sight, keep going after it. The simulator and the
app both run this class.

    released(t)    a shot is on its way (tell it when the player gets the ball)
    see(...)       every camera frame
    think(...)     about 10 times a second
    command(...)   about 50 times a second: wheel command
    done()         the pocket's beam-break sensor saw the ball
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np

from .config import Config
from .dynamics import BallDynamics
from .geometry import Camera
from .intercept import Plan, Search, drive, plan
from .tracker import BallTracker, Detection

Pose = Tuple[float, float, float]


class Fetcher:
    def __init__(self, cfg: Config, predictive: bool = True):
        """predictive=False waits until the ball is below 1 m/s, for comparison."""
        self.cfg, self.predictive = cfg, predictive
        self.tracker, self.dyn = BallTracker(cfg), BallDynamics(cfg)
        self.done()

    def done(self) -> None:
        self.tracker.reset()
        self.search = Search(self.cfg)
        self.plan: Optional[Plan] = None
        self.path: Optional[np.ndarray] = None   # predicted from the last think() on
        self._ball: Optional[np.ndarray] = None  # state now, moved on between thinks
        self._t = 0.0
        self._released: Optional[float] = None

    def released(self, t: float) -> None:
        self._released = t

    def see(self, t: float, cam: Camera, detections: List[Detection]) -> None:
        """t and cam: when the frame was captured, and where the camera was then."""
        self.tracker.update(t, cam, detections)

    def think(self, t: float, pose: Pose, speed: float,
              player: Optional[Tuple[float, float]] = None) -> None:
        tr, pc = self.tracker, self.cfg.planner
        self.plan = self.path = self._ball = None
        if not tr.ready:
            return
        if not tr.loose:             # a shot on its way: remember where it is going
            self.search.remember(self.dyn.path(tr.x, tr.bounced, 2.0, pc.dt), t)
            return
        S, hit = self.dyn.step(tr.x[None], min(max(t - tr.t, 1e-4), 0.05), tr.bounced)
        self._ball, self._t = S[0], t
        self.path = self.dyn.path(S[0], tr.bounced or bool(hit[0]), pc.horizon_s, pc.dt)
        self.search.remember(self.path, t)
        slow = S[0, 2] < 0.3 and np.linalg.norm(S[0, 3:]) < 1.0
        if self.predictive or slow:
            self.plan = plan(self.path, pose, speed, self.cfg, player)

    def command(self, t: float, pose: Pose) -> Tuple[float, float]:
        """Wheel command (v m/s, w rad/s)."""
        if self._ball is not None:
            if t > self._t:
                self._ball = self.dyn.step(self._ball[None], min(t - self._t, 0.05), True)[0][0]
                self._t = t
            return drive(self.plan, pose, self._ball, self.cfg)
        if self.tracker.ready:       # a shot in the air: stay, and keep it in view
            return 0.0, 0.0
        if self.search.path is None and self._released is not None \
                and t - self._released > self.cfg.planner.unseen_s:
            self.search.start(pose, t)
        return self.search.drive(t, pose)
