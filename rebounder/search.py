"""
search.py

Where to look for a ball that is out of sight.

Several hundred guesses of where the ball is: spread round the predicted path
at first, and a few anywhere nearby. Every camera picture without a ball
makes the guesses in view less likely, but not those behind a person, too far
off, or on the floor right in front of the robot, which the camera can't see.
The robot then turns or drives to wherever it gets to see the most of what is
left for the time it takes. For a ball at its feet that is one step back.
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import numpy as np

from .config import Config
from .geometry import Camera
from .nav import Navigator

Pose = Tuple[float, float, float]


def _wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


class Search:
    N = 400
    LOOK = 1.2                       # turning speed while looking (rad/s)
    BACK = 0.8                       # how far to step back (m)
    NEAR, FAR = 0.95, 10.0           # where the camera finds a ball on the floor (m)
    WIDE = 0.75                      # half of the view that counts (rad), a bit inside the edge
    ANYWHERE = 0.1                    # share of the guesses that don't trust the prediction
    SETTLE = 5.0                     # added to the time of every option (s): without it the robot
                                     # keeps taking quick looks that show little
    HURRY = 8.0                      # seeing it this much later is worth 1/e as much (s)
    SURE = 20                        # tracked for this many plans (0.1 s each), it was the ball
    MEMORY = 20.0                    # looks stay valid this long (s): the ball lies still by then

    def __init__(self, cfg: Config, nav: Navigator):
        self.cfg, self.nav = cfg, nav
        self.rng = np.random.default_rng(0)
        self.path: Optional[np.ndarray] = None
        self._guess = False          # are there guesses for this path yet?
        self._looks: list = []       # (time, x, y, heading, people then) without a ball
        self._before: Optional[np.ndarray] = None      # places from an earlier sighting
        self._heading, self._view, self._planned = 0.0, None, -1.0
        self._sure = 0               # how many plans long the ball has been tracked
        self._reach = 8.0            # how far out "anywhere" goes (m)

    # -- where it could be -------------------------------------------------
    def remember(self, path: np.ndarray, t: float) -> None:
        """path: predicted ball states from time t on. Call it while the ball is tracked."""
        if self._guess:              # it was lost: this may be the ball, or something else
            k = self.rng.choice(self.N, self.N, p=self.w / self.w.sum())
            self._before = self.guesses(t + 3.0)[k]      # it rolls on while the robot looks at this
            self._sure = 0
        self._sure += 1
        self.path, self.t = path, t
        self._guess = False          # made when they are needed
        self._spread, self._reach, self._any_way = 0.3, 8.0, False

    def shot(self, p, t: float) -> None:
        """A shot is about to come off the hoop at p, to any side but mostly into the court."""
        s = self._rolled(2.5, np.arange(int(self.cfg.planner.horizon_s / self.cfg.planner.dt))
                         * self.cfg.planner.dt)
        o = np.zeros(len(s))
        self.remember(np.column_stack([p[0] + s, o + p[1], o, o + 2.5, o, o]), t)
        self._any_way = True

    def _rolled(self, v: float, t):
        """How far a ball rolls in t seconds, starting at v."""
        a = 1.2 * self.cfg.dynamics.roll_decel_mps2      # and some air drag
        t = np.minimum(t, v / a)
        return v * t - a * t * t / 2

    def moved(self, shift) -> None:
        """The robot's position was corrected: everything it saw moves along."""
        if self.path is not None:
            self.path = np.column_stack([shift(self.path[:, :2]), self.path[:, 2:]])
            if self._guess:
                self._off = shift(self._from + self._off) - shift(self._from)
                self._from = shift(self._from)
                self._any = shift(self._any)
                if self._view is not None:       # keep going: these are small steps
                    self._view = (shift(self._view[0]), *self._view[1:])
        if self._before is not None:
            self._before = shift(self._before)

    def _begin(self) -> None:
        rng, n = self.rng, self.N
        self._from, self._area = self.path[0, :2].copy(), self.nav.scene(self.t)
        a, k = rng.normal(0, 0.2, n), rng.normal(1.0, 0.2, n)
        if self._any_way:
            a, k = rng.normal(0, 1.2, n), rng.uniform(0.2, 1.8, n)
        self._turn = np.stack([k * np.cos(a), k * np.sin(a)], axis=1)
        self._off = rng.normal(0, self._spread, (n, 2))
        m = int(self.ANYWHERE * n)
        r, b = self._reach * np.sqrt(rng.random(m)), rng.uniform(-np.pi, np.pi, m)
        self._any = (self._from + self.path[-1, :2]) / 2 + np.column_stack([r * np.cos(b), r * np.sin(b)])
        # Seen for a moment only, it may have been something else: mostly keep the old guesses.
        old = 1 - max(self._sure / self.SURE, 0.15) if self._before is not None else 0
        if old > 0:
            self._any = np.vstack([self._any, self._before[:int(old * (n - m))]])
        self.w = np.full(n, 1.0 / n)
        self._guess = True
        if old < 0.5:
            self._view = None        # else finish what it was doing
        for look in self._looks:     # what was seen before still counts
            if look[0] >= self.t - self.MEMORY:
                self._cross_off(*look)
        self._fresh = self.w.sum()

    def _cross_off(self, t: float, x: float, y: float, heading: float, people) -> None:
        self.w *= 1 - self._seen(self.guesses(t), x, y, np.array([heading]), people)[0]

    def guesses(self, t: float) -> np.ndarray:
        """(N, 2) places on the floor; self.w is how likely each one is."""
        if not self._guess:
            self._begin()
        dt, last = self.cfg.planner.dt, len(self.path) - 1
        i = int(np.clip((t - self.t) / dt, 0, last))
        x, y = self.path[i, :2] - self._from
        if i == last:                # it rolls on after the end of the prediction
            v = self.path[-1, 3:5]
            speed = max(np.hypot(*v), 1e-6)
            x, y = [x, y] + v / speed * self._rolled(speed, t - self.t - last * dt)
        c, s = self._turn.T
        P = self._from + self._off + np.column_stack([c * x - s * y, s * x + c * y])
        P[:len(self._any)] = self._any
        return self._area.settle(P)

    def _seen(self, P: np.ndarray, x: float, y: float, headings: np.ndarray, people=None) -> np.ndarray:
        """(headings, N): chance that one look from there would find a ball at each P."""
        d = P - [x, y]
        far = np.linalg.norm(d, axis=1)
        chance = np.interp(far, (self.NEAR, self.NEAR + 0.01, 0.6 * self.FAR, self.FAR, 1.4 * self.FAR),
                           (0, 0.6, 0.6, 0.2, 0))
        for p, r in self._people() if people is None else people:    # behind somebody
            u = np.clip((p - [x, y]) @ d.T / np.maximum(far, 1e-6) ** 2, 0, 1)
            gap = np.linalg.norm([x, y] + u[:, None] * d - p, axis=1)
            chance = np.where((u < 0.95) & (gap < r), 0.0, chance)
        return chance * (np.abs(_wrap(np.arctan2(d[:, 1], d[:, 0]) - headings[:, None])) < self.WIDE)

    def _people(self) -> list:
        return [(q.p.copy(), q.r) for q in self.nav.people]

    def looked(self, t: float, cam: Camera) -> None:
        """A picture taken from cam showed no ball."""
        if self._looks and t - self._looks[-1][0] < 0.2:
            return                   # pictures right after each other all miss for the same reason
        look = (t, cam.pos[0], cam.pos[1], math.atan2(cam.R[2, 1], cam.R[2, 0]), self._people())
        self._looks = [q for q in self._looks if t - q[0] < self.MEMORY] + [look]
        if self.path is None or not self._guess:
            return
        self._cross_off(*look)
        if self.w.sum() < 0.1 * self._fresh:         # looked nearly everywhere: further out
            self._reach = min(self._reach + 6.0, 26.0)
            self._spread = min(2 * self._spread + 0.5, 4.0)
            self._begin()

    # -- where to look from ------------------------------------------------
    def _choose(self, t: float, pose: Pose) -> None:
        P, here = self.guesses(t), np.array(pose[:2])
        w = self.w / self.w.sum()
        rc, scene = self.cfg.robot, self.nav.scene(t)
        h = np.array([math.cos(pose[2]), math.sin(pose[2])])
        options = []                 # (share of the guesses seen per second, place, heading, backwards)

        def worth(looks, times, end):
            """looks: (n, N) chances, one row per moment in times. Seeing it sooner is better."""
            new = np.diff(np.maximum.accumulate(looks, axis=0), axis=0, prepend=0) @ w
            return np.cumsum(new * np.exp(-times / self.HURRY)) / (end + self.SETTLE)

        # Turn on the spot. Everything the camera passes on the way counts.
        step = np.arange(1, 17) * math.pi / 8
        for side in (1, -1):
            took = step / self.LOOK
            rate = worth(self._seen(P, *here, pose[2] + side * step), took, took + 0.4)
            i = int(np.argmax(rate))
            options.append((rate[i], here, pose[2] + side * step[i], False))

        back = here - self.BACK * h
        if scene.free(back)[0] and (scene.leaving(here).gaps(here, back) >= 0).all():
            took = np.array([self.BACK / 0.4])
            rate = worth(self._seen(P, *back, np.array([pose[2]])), took, took + 0.4)
            options.append((rate[-1], back, pose[2], True))

        # Drive towards one of the guesses, to 2 or 5 m short of it, and see what is on the way.
        for p in P[self.rng.choice(len(P), 12, p=w)]:
            d = p - here
            far = np.linalg.norm(d)
            turn = float(_wrap(math.atan2(d[1], d[0]) - pose[2]))
            for short in (2.0, 5.0):
                at = p - d / max(far, 1e-6) * short
                if far < short + 1.0 or not scene.free(at)[0]:
                    continue
                look = np.array([pose[2] + turn])
                seen = np.vstack([self._seen(P, *q, look) for q in (here, (here + at) / 2, at)])
                took = abs(turn) / rc.w_max + (far - short) / rc.v_max * np.array([0, 0.5, 1])
                options.append((worth(seen, took, took[-1] + 1.0)[-1], at, pose[2] + turn, False))
        self._view, self._planned = max(options, key=lambda q: q[0])[1:], t

    def _stale(self, t: float, pose: Pose) -> bool:
        """Time to choose again?"""
        if self._view is None or t - self._planned > 6.0:
            return True
        at, heading, _ = self._view
        return bool(np.linalg.norm(at - pose[:2]) < 0.3 and abs(heading - pose[2]) < 0.1)

    def drive(self, t: float, pose: Pose) -> Tuple[float, float]:
        """Wheel command (v m/s, w rad/s)."""
        if self.path is None:
            return 0.0, 0.0
        rc = self.cfg.robot
        # Counted on past half a turn, so that a whole turn to one side stays that.
        self._heading += float(_wrap(pose[2] - self._heading))
        pose = (pose[0], pose[1], self._heading)
        if not self._guess:
            self._begin()
        if self._stale(t, pose):
            self._choose(t, pose)
        at, heading, rear = self._view
        here = np.array(pose[:2])
        if rear and np.linalg.norm(at - here) > 0.1:
            h = np.array([math.cos(pose[2]), math.sin(pose[2])])
            if (at - here) @ h < 0:
                return -0.4, 0.0
        elif np.linalg.norm(at - here) > 0.3:
            way = self.nav.way(t, pose, at)
            if way is None:
                self._view = None    # not that way: choose again
                return 0.0, 0.0
            d = way - here
            err = float(_wrap(math.atan2(d[1], d[0]) - pose[2]))
            return rc.v_max * max(0.0, math.cos(err)) ** 3, float(np.clip(4 * err, -rc.w_max, rc.w_max))
        err = heading - pose[2]      # not wrapped: which way round matters
        return 0.0, float(np.clip(4 * err, -self.LOOK, self.LOOK))
