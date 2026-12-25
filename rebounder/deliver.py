"""
deliver.py

The whole round: fetch the ball, take it to the thrower, let it go there, and
be back in place for the next shot. The thrower doesn't move. Its dock is a
flared opening on the floor that rollers lift the ball out of.

The robot doesn't stop to hand the ball over. It comes in on the dock's axis,
and once the ball would roll into the opening from there, it spins the roller
backwards and brakes. The ball rolls the last half metre by itself.

    released(t)                  as in fetch.py, and so are see() and think()
    run(t, pose, holding)        about 50 times a second: wheel command and roller

States: wait, fetch, check (can't get at the ball: look at the thrower's tags to
be sure of the position), bring, back (missed the line: reverse and try again),
drop, home.
"""

from __future__ import annotations

import math
from typing import Tuple

import numpy as np

from .config import RIM, Config
from .fetch import Fetcher, Pose


def _wrap(a: float) -> float:
    return math.remainder(a, 2 * math.pi)


class Rounds(Fetcher):
    def __init__(self, cfg: Config, predictive: bool = True):
        super().__init__(cfg, predictive)
        x, y, deg = cfg.dock.at
        self._at, self._way_in = np.array([x, y], float), math.radians(deg)
        self.state, self._since = "wait", 0.0
        self._dropped = -math.inf    # when a ball was last let go at the dock
        self._gone = None            # since when the pocket has been empty on the way
        self._way_clear = -math.inf  # when nobody was between the robot and the opening
        self._out = -math.inf        # when the last shot was released
        self._idle = 0.0             # last time it wasn't standing about with a ball to fetch
        self._checked = False        # looked at the tags because a ball couldn't be had
        self._shot = False           # a shot came while there was still a ball on board

    def released(self, t: float) -> None:
        super().released(t)
        self._out = t
        self._checked = False
        if self.state in ("wait", "home"):
            self._go("fetch", t)
        else:
            self._shot = True

    def _go(self, state: str, t: float) -> None:
        self.state, self._since = state, t

    def think(self, t, pose, speed, player=None) -> None:
        if self.state in ("fetch", "home", "wait"):
            super().think(t, pose, speed, player)
        else:
            self.plan = self.path = self._ball = None
            self._speed = speed

    def run(self, t: float, pose: Pose, holding: bool) -> Tuple[float, float, int]:
        """
        Wheel command (v m/s, w rad/s) and roller: 1 in, -1 out, 0 off.
        holding: the beam across the pocket is broken.
        """
        if holding and self.state in ("wait", "fetch", "check", "home"):
            self.done()
            self._go("bring", t)
        if self.state != "fetch" or not self.tracker.ready or abs(self._speed) > 0.1:
            self._idle = t
        if self.state == "fetch" and not self._checked and t > self._until \
                and (self.tries >= 3 or t - self._idle > 5.0):
            # The ball is there and can't be had, so the robot may not be where it thinks:
            # have a look at the tags on the thrower, then try again.
            self._checked = True
            self._go("check", t)
        if self.state in ("home", "wait") and self._missed(t):
            self._go("fetch", t)
        if self.state == "fetch" and self._dropped > self._out and not self.tracker.ready \
                and t - self._since > 10.0:  # no ball there after all
            self._go("home", t)
        if self.state in ("bring", "back"):
            if holding:
                self._gone = None
            elif self._gone is None:
                self._gone = t
            elif t - self._gone > 0.3:       # it got away
                h = np.array([math.cos(pose[2]), math.sin(pose[2])])
                self.search.remember(np.array([[*(pose[:2] + self.cfg.robot.mouth_m * h), 0, 0, 0, 0]]), t)
                self._gone = None
                self._go("fetch", t)
        if self.state == "drop" and t - self._since > self.cfg.dock.eject_s:
            if holding:                      # stuck: once more
                self._go("back", t)
            else:
                self._dropped = t
                self._go("fetch" if self._shot else "home", t)
                self._shot = False

        if self.state == "fetch":
            return (*self.command(t, pose), 1)
        v, w, roller = getattr(self, "_" + self.state)(t, pose)
        most = self.cfg.robot.a_side / max(abs(self._speed), 0.1)
        return self.nav.limit(t, pose, v), float(np.clip(w, -most, most)), roller

    # -- one method per state ----------------------------------------------
    def _wait(self, t: float, pose: Pose):
        err = _wrap(math.atan2(RIM[1] - pose[1], RIM[0] - pose[0]) - pose[2])
        return 0.0, self._turn(5 * err), 1

    def _bring(self, t: float, pose: Pose):
        d, rc = self.cfg.dock, self.cfg.robot
        ahead, left, err = self.from_dock(pose)
        side = left + ahead * math.tan(np.clip(err, -1, 1))      # where the ball would cross the opening
        lined_up = abs(side) < d.aim_m and abs(err) < 0.2
        if d.stop_m < ahead < d.release_m and lined_up and self._speed < d.drop_mps + 0.1:
            self._go("drop", t)
            return self._drop(t, pose)
        if ahead < d.stop_m and abs(left) < 1.0 and abs(err) < 1.0:
            self._go("back", t)
            return self._back(t, pose)

        # Aim for a point on the axis that moves in as the robot gets closer. If somebody
        # stands on it, or between it and the opening: further in.
        far = math.hypot(ahead - d.stop_m, left)
        goals = [self.dock_point(a) for a in (np.clip(0.5 * far + d.stop_m, 1.2, 3.0), 2.0, 1.6, 1.2)]
        free = self.nav.scene(t).free(np.array(goals))
        ok = [f and self.nav.clear(g, goals[-1], t) for f, g in zip(free, goals)]
        in_front = 0 < ahead < 3.0 and abs(left) < 0.4 * (ahead - d.stop_m) + 0.05
        if in_front and not (any(ok) and (abs(err) > 1.2 or self._blocked(t, pose, ahead))):
            # Follow the axis in. With somebody right at the opening, limit() makes it wait here.
            turn = _wrap(math.atan2(-left, max(0.5 * ahead, 0.5)) - err)
            v = math.sqrt(d.drop_mps ** 2 + 1.6 * rc.a_max * max(ahead - d.release_m, 0.0))
        else:
            goal = goals[int(np.argmax(ok))]
            turn = self._to(t, pose, goal)
            # Slow enough by then to turn into the axis there and not swing past it.
            to = goal - pose[:2]
            corner = abs(_wrap(math.atan2(to[1], to[0]) - self._way_in))
            room = 0.5 * self.from_dock((*goal, 0.0))[0] if corner < 2.5 else 0.3
            v = math.sqrt(rc.a_side * room / max(math.tan(min(corner, 2.5) / 2), 0.05)
                          + 1.6 * rc.a_max * float(np.linalg.norm(to)))
        return min(v, rc.v_max) * max(0.0, math.cos(turn)) ** 3, self._turn(4 * turn), 1

    def _blocked(self, t: float, pose: Pose, ahead: float) -> bool:
        """Somebody has been between the robot and the opening for a while. Most just walk past."""
        if self.nav.clear(pose[:2], self.dock_point(min(self.cfg.dock.release_m, ahead)), t):
            self._way_clear = t
        return t - self._way_clear > self.cfg.dock.patience_s

    def _back(self, t: float, pose: Pose):
        if self.from_dock(pose)[0] > self.cfg.dock.release_m + 0.6 or t - self._since > 4.0:
            self._go("bring", t)
        return -0.5, 0.0, 1

    def _drop(self, t: float, pose: Pose):
        return 0.0, 0.0, -1

    def _check(self, t: float, pose: Pose):
        goal = self.dock_point(2.0)
        err = _wrap(math.atan2(self._at[1] - pose[1], self._at[0] - pose[0]) - pose[2])
        if np.linalg.norm(goal - pose[:2]) < 0.4 and abs(err) < 0.2 or t - self._since > 25.0:
            self.tries = 0
            self._go("fetch", t)
            return 0.0, 0.0, 1
        if np.linalg.norm(goal - pose[:2]) < 0.4:
            return 0.0, self._turn(3 * err), 1
        turn = self._to(t, pose, goal)
        return self.cfg.robot.v_max * max(0.0, math.cos(turn)) ** 3, self._turn(4 * turn), 1

    def _home(self, t: float, pose: Pose):
        rc = self.cfg.robot
        d = np.array(rc.home) - pose[:2]
        far = float(np.linalg.norm(d))
        if far < 0.15:
            self._go("wait", t)
            return self._wait(t, pose)
        turn = self._to(t, pose, rc.home)
        v = min(rc.v_max, math.sqrt(1.6 * rc.a_max * far))
        return v * max(0.0, math.cos(turn)) ** 3, self._turn(4 * turn), 1

    # ----------------------------------------------------------------------
    def _to(self, t: float, pose: Pose, goal) -> float:
        """How far to turn to be on the way to goal."""
        way = self.nav.way(t, pose, goal)
        if way is None:              # somebody is there, or in between: get closer meanwhile
            near = self.nav.scene(t).beside(goal)
            way = self.nav.way(t, pose, near)
            if way is None:
                way = near
        return _wrap(math.atan2(way[1] - pose[1], way[0] - pose[0]) - pose[2])

    def _turn(self, w: float) -> float:
        return float(np.clip(w, -self.cfg.robot.w_max, self.cfg.robot.w_max))

    def _missed(self, t: float) -> bool:
        """A ball lies about next to the thrower after the drop: it didn't go in."""
        if self._ball is None or not 1.0 < t - self._dropped < 8.0 or t - self.tracker.t > 0.2:
            return False
        ahead, left, _ = self.from_dock((*self._ball[:2], 0.0))
        return self._ball[2] < 0.5 and np.linalg.norm(self._ball[3:5]) < 2.5 and (ahead > 0.1 or abs(left) > 0.5)

    def dock_point(self, ahead: float) -> np.ndarray:
        """The point on the dock's axis this far in front of the opening."""
        return self._at - ahead * np.array([math.cos(self._way_in), math.sin(self._way_in)])

    def from_dock(self, pose) -> Tuple[float, float, float]:
        """How far in front of the opening, how far left of the axis (looking in), and heading error."""
        d = np.array(pose[:2]) - self._at
        c, s = math.cos(self._way_in), math.sin(self._way_in)
        return float(-(d @ [c, s])), float(d @ [-s, c]), _wrap(pose[2] - self._way_in)
