"""
director.py

When to turn the camera and how fast.

Viewers want a picture that stands still. So there is one view for each half
of the court, and the camera holds it while play stays in that half, whatever
the ball does. It turns, once, when play is on its way to the other half. In
between it leaves the view only if the ball would go out of the picture.

If the ball can't be seen, the players decide which half it is. Players are
people who move; spectators mostly don't. If there are none either, play is
in the other half: it looks there, then at both ends in turn, and after a
while waits at half court.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

import numpy as np

from .config import DirectorConfig, MotorConfig
from .track import Track


@dataclass
class Command:
    t: float
    speed_dps: float                 # + turns right
    turning: bool
    pan_deg: float                   # where the camera points now, as far as known
    aim_deg: float
    why: str                         # "ball", "players", "search" or "nothing"


class Director:
    def __init__(self, cfg: DirectorConfig, motor: MotorConfig, half_deg: float):
        self.c, self.m, self.half = cfg, motor, half_deg
        self.speed = self.want = 0.0
        self.turning = False
        self.players: Optional[float] = None
        self._t_players = -math.inf
        self._people: deque = deque(maxlen=cfg.looks)
        self._t_play = 0.0                            # last time there was something to follow
        self._t_ran = -math.inf                       # when it was on its way to the other half
        self._arrived: Optional[float] = None
        self._play: Optional[float] = None            # where play is, smoothed
        self._drift = 0.0
        self._t_half = -math.inf
        self._t_home = -math.inf
        self._half = 0                                # which half is shown: -1 left, 1 right, 0 the middle
        self._off_since: Optional[float] = None
        self._ends = 0                                # looked at so far
        self._aim: Optional[float] = None
        self._rate = 0.0
        self._t: Optional[float] = None

    def see_players(self, t: float, people: Sequence[Tuple[float, float]]) -> None:
        """people: directions of everybody's feet."""
        now = np.asarray(people, float).reshape(-1, 2)
        stood = np.zeros(len(now))
        for before in self._people:
            if len(before) and len(now):
                stood += np.linalg.norm(now[:, None] - before[None], axis=2).min(1) < self.c.stand_deg
        full = len(self._people) == self.c.looks
        self._people.append(now)
        walking = now[stood < self.c.looks / 2, 0]
        if not full or len(walking) < self.c.min_players:
            return
        middle = float(np.median(walking))
        dt = t - self._t_players
        if self.players is None or dt > 3:
            self.players = middle
        else:
            self.players += (1 - math.exp(-dt / self.c.players_smooth_s)) * (middle - self.players)
        self._t_players = t

    def _home(self, play: float, now: float) -> None:
        """Which half of the court to show. Changes only when play is clearly on its way to the other one."""
        c, dt = self.c, now - self._t_home
        self._t_home = now
        if self._play is None or dt > 1:
            self._play, self._drift = play, 0.0
        elif dt > 0:
            k = 1 - math.exp(-dt / c.side_s)
            step = k * (play - self._play)
            self._play += step
            self._drift += k * (step / dt - self._drift)
        if self._half == 0:
            if abs(self._play) > c.side_deg:
                self._half, self._t_half = (1 if self._play > 0 else -1), now
        elif (self._leaving() and self._half * (self._play + c.ahead_s * self._drift) < c.side_deg
              and now - self._t_half > c.settle_s):
            self._half, self._t_half = -self._half, now

    def _leaving(self) -> bool:
        return self._half * self._drift < -self.c.leave_dps

    def update(self, now: float, pan: float, ball: Optional[Track], fresh: bool = True) -> Command:
        c, m = self.c, self.m
        dt = 0.0 if self._t is None else min(now - self._t, 0.2)
        self._t = now
        players = self.players if now - self._t_players < 1.0 else None
        gain, why, urgent = c.gain, "nothing", False
        aim = pan
        # The longer the ball is out of sight, the less it counts.
        trust, b = 0.0, 0.0
        if fresh and ball is not None:
            here, _, v = ball.at(now)
            b = here + v * c.lead_s
            trust = min(max(1 - (now - ball.seen - 0.3) / 0.6, 0.0), 1.0)
        if fresh and (ball is not None or players is not None):
            why = "ball" if ball is not None else "players"
            play = b if players is None else players if ball is None else players + 0.5 * trust * (b - players)
            # While the camera turns, the people in the picture say more about the camera than about play.
            if ball is not None or abs(self.speed) < 3:
                self._home(play, now)
            aim = self._half * c.half_court_deg
            if ball is None and self._half * (self._play or 0.0) < c.half_court_deg / 2 and now - self._t_half > c.settle_s:
                aim = pan                             # it may be leaving: don't turn away from it
            if ball is not None:
                zone = (c.leave_zone if self._leaving() else c.ball_zone) * self.half
                aim += trust * (min(max(aim, b - zone), b + zone) - aim)
                if trust > 0.5 and abs(b - pan) > c.edge * self.half:
                    gain, urgent = c.edge_gain, True
        if why != "nothing" or not fresh:
            self._t_play, self._arrived, self._ends = now, None, 0
            seen = b if ball is not None else players if players is not None else pan
            if self._half * (seen - pan) < -c.exit * self.half or self._leaving():
                self._t_ran = now
        elif now - self._t_play > (c.search_run_s if self._t_play - self._t_ran < 1.5 else c.search_after_s):
            # This half was in the picture and play isn't there: start with the other one.
            if self._arrived is None and self._ends == 0:
                self._half, self._t_half, self._ends = -self._half or 1, now, 1
            resting = self._ends > c.search_turns
            aim, why = 0.0 if resting else self._half * c.half_court_deg, "search"
            if self._arrived is None:
                self._arrived = math.inf
            if abs(aim - pan) < c.start * self.half:
                self._arrived = min(self._arrived, now)
                if now - self._arrived > (c.rest_s if resting else c.search_wait_s):
                    self._half, self._t_half, self._arrived = -self._half, now, math.inf
                    self._ends = 1 if resting else self._ends + 1
        aim = min(max(aim, m.min_deg), m.max_deg)

        # The aim's own speed. A jump (the ball was found again somewhere else) is not a speed.
        if dt > 0 and self._aim is not None and why in ("ball", "players"):
            raw = (aim - self._aim) / dt
            if abs(raw) < 2 * m.max_speed_dps:
                self._rate += (1 - math.exp(-dt / c.smooth_s)) * (raw - self._rate)
        elif why != "nothing":
            self._rate = 0.0
        self._aim = aim if why != "nothing" else None
        follow = min(abs(self._rate) / c.run_dps, 1.0) * self._rate

        off = aim - pan
        # From the middle it must always go to a half, also where that is not far.
        start = min(c.start * self.half, 0.65 * min(c.half_court_deg, m.max_deg, -m.min_deg))
        if why == "nothing":
            self.turning = False
        elif abs(off) > start:
            self._off_since = now if self._off_since is None else self._off_since
            if urgent or why == "search" or now - self._off_since >= c.wait_s:
                self.turning = True
        elif abs(off) < c.stop * self.half and abs(self._rate) < 4:
            self.turning = False

        if abs(off) < start:
            self._off_since = None

        want = 0.0
        if self.turning:
            # never faster than it can still stop at the aim
            back = math.copysign(min(gain * abs(off), math.sqrt(1.4 * m.max_accel_dps2 * abs(off))), off)
            top = m.max_speed_dps if urgent or why == "search" else min(c.calm_dps, m.max_speed_dps)
            want = min(max(follow + back, -top), top)
        self.want += (1 - math.exp(-dt / c.ease_s)) * (want - self.want)
        step = m.max_accel_dps2 * dt
        self.speed += min(max(self.want - self.speed, -step), step)
        # The end of its travel has the last word.
        room = (m.max_deg - pan) if self.speed > 0 else (pan - m.min_deg)
        room = max(room - abs(self.speed) * m.delay_s, 0.0)
        self.speed = math.copysign(min(abs(self.speed), math.sqrt(m.max_accel_dps2 * room)), self.speed)
        if not self.turning and abs(self.speed) < 0.05:
            self.speed = self.want = 0.0
        return Command(now, self.speed, self.turning, pan, aim, why)
