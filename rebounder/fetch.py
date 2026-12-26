"""
fetch.py

One ball, from the shot until it is in the pocket: track it, plan, drive, and
if it gets away or out of sight, keep going after it. The simulator and the
app both run this class.

    released(t)    a shot is on its way (tell it when the player gets the ball)
    see(...)       every camera frame
    nav.see(...)   people found in a frame, a few times a second
    think(...)     about 10 times a second
    command(...)   about 50 times a second: wheel command
    done()         the pocket's beam-break sensor saw the ball
"""

from __future__ import annotations

import math
from typing import List, Optional, Tuple

import numpy as np

from .config import RIM, Config
from .dynamics import BallDynamics
from .geometry import Camera
from .intercept import Plan, drive, plan
from .nav import Navigator
from .search import Search
from .tracker import BallTracker, Detection

Pose = Tuple[float, float, float]


class Fetcher:
    CREEP_S, BACK_S = 4.0, 1.6       # at most this long towards a ball it got stuck in front of, then back

    def __init__(self, cfg: Config, predictive: bool = True):
        """predictive=False waits until the ball is below 1 m/s, for comparison."""
        self.cfg, self.predictive = cfg, predictive
        self.tracker, self.dyn = BallTracker(cfg), BallDynamics(cfg)
        self.nav = Navigator(cfg)
        self.done()

    def done(self) -> None:
        self.tracker.reset()
        self.search = Search(self.cfg, self.nav)
        self.plan: Optional[Plan] = None
        self.path: Optional[np.ndarray] = None   # predicted from the last think() on
        self._ball: Optional[np.ndarray] = None  # state now, moved on between thinks
        self._t = self._speed = 0.0
        self._stood = 0.0            # last time it wasn't standing right in front of a ball that lies still
        self.tries = 0               # how often it crept up to this ball
        self._until = -1.0           # creeping up to such a ball, and back, until then
        self._released: Optional[float] = None
        self._seen = False           # loose ball seen: what is up in the air after that is something else

    def released(self, t: float) -> None:
        self._released = t

    def see(self, t: float, cam: Camera, detections: List[Detection]) -> None:
        """t and cam: when the frame was captured, and where the camera was then."""
        self.tracker.update(t, cam, detections)
        if self.tracker.x is None:
            self.search.looked(t, cam)

    def moved(self, old: Pose, new: Pose) -> None:
        """
        The robot turns out to be at `new`, not `old`. What it saw was measured
        from where it is, so that moves along.
        """
        a = new[2] - old[2]
        R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])

        def shift(p):
            return (p - old[:2]) @ R.T + new[:2]

        if self.tracker.x is not None:
            x = self.tracker.x
            x[:2], x[3:5] = shift(x[:2]), R @ x[3:5]
        self.search.moved(shift)
        for q in self.nav.people:
            q.p, q.v = shift(q.p), R @ q.v

    def think(self, t: float, pose: Pose, speed: float,
              player: Optional[Tuple[float, float]] = None) -> None:
        tr, pc = self.tracker, self.cfg.planner
        self.plan = self.path = self._ball = None
        self._speed = speed
        if not tr.ready:
            return
        if not tr.loose:             # a shot on its way: it could come off the hoop to any side
            late = self._released is not None and t - self._released > pc.unseen_s
            if not self._seen and not late:
                self.search.shot((RIM[0] + 0.5, RIM[1]), t)
            return
        self._seen = True
        S, hit = self.dyn.step(tr.x[None], min(max(t - tr.t, 1e-4), 0.05), tr.bounced)
        self._ball, self._t = S[0], t
        self.path = self.dyn.path(S[0], tr.bounced or bool(hit[0]), pc.horizon_s, pc.dt)
        self.search.remember(self.path, t)
        slow = S[0, 2] < 0.3 and np.linalg.norm(S[0, 3:]) < 1.0
        if self.predictive or slow:
            self.plan = plan(self.path, pose, speed, self.cfg, player,
                             self.nav.scene(t))

    def command(self, t: float, pose: Pose) -> Tuple[float, float]:
        """Wheel command (v m/s, w rad/s)."""
        v, w = self._command(t, pose)
        ball = self._ball
        near = ball is not None and np.hypot(*(ball[:2] - pose[:2])) < self.cfg.robot.mouth_m + 0.6
        most = self.cfg.robot.a_side / max(abs(self._speed), 0.1)
        v, w = self.nav.limit(t, pose, v, near), float(np.clip(w, -most, most))
        if t < self._until or not (near and np.hypot(*ball[3:5]) < 0.3 and abs(v) < 0.05 and abs(w) < 0.3 and abs(self._speed) < 0.1):
            self._stood = t
        if t - self._stood > 0.7:
            self._until, self._stood, self.tries = t + self.CREEP_S + self.BACK_S, t, self.tries + 1
        return self._creep(t, pose) if t < self._until else (v, w)

    def _creep(self, t: float, pose: Pose) -> Tuple[float, float]:
        """
        It stands right in front of a ball that lies still, because by the map there is a wall or a bench. The
        map may be 0.3 m off, but the ball is in view, and up to the ball the floor is free: go and get it, slowly.
        If that fails, step back to see the ball again.
        """
        ball, rc = self._ball, self.cfg.robot
        if self._until - t < self.BACK_S:
            return self.nav.limit(t, pose, -0.4), 0.0
        rel = None if ball is None else ball[:2] - pose[:2]
        if rel is None or self.plan is None or np.hypot(*ball[3:5]) > 0.3 or np.hypot(*rel) < rc.pocket_m - 0.1:
            self._until = min(self._until, t + self.BACK_S)
            return 0.0, 0.0
        err = math.remainder(math.atan2(rel[1], rel[0]) - pose[2], 2 * math.pi)
        h = np.array([math.cos(pose[2]), math.sin(pose[2])])
        inside = self.nav.area.inside(pose[:2] + 0.1 * h)[0]     # the axle never leaves the boundary
        v = self.nav.slow(t, pose, self.cfg.planner.creep_mps) if abs(err) < 0.15 and inside else 0.0
        return v, float(np.clip(5 * err, -1.0, 1.0))

    def _command(self, t: float, pose: Pose) -> Tuple[float, float]:
        if self._ball is not None:
            if t > self._t:
                self._ball = self.dyn.step(self._ball[None], min(t - self._t, 0.05), True)[0][0]
                self._t = t
            return drive(self.plan, pose, self._ball, self.cfg, self.nav, t)
        if self.tracker.ready:       # a shot in the air: stay, and keep it in view
            return 0.0, 0.0
        if self.search.path is None and self._released is not None \
                and t - self._released > self.cfg.planner.unseen_s:
            self.search.shot((RIM[0] + 0.5, RIM[1]), self._released + 1.0)   # about when it got there
        return self.search.drive(t, pose)
