"""
director.py

When to turn the camera and how fast.

Chasing the ball itself makes viewers seasick: it swings from side to side
with every pass. A camera operator frames the group of players, lets the ball
wander inside the picture, and turns only when play really moves. So the aim
is the middle of the players, pulled over as far as needed to keep the ball
well inside the picture. Nothing moves until the aim is clearly off; then the
camera turns in one go until it is right again. If the ball can't be seen the
players alone decide, and if there are none either it looks at both ends of
the court in turn, and after a while waits at half court. Players are people
who move; spectators mostly don't.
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
        self._ran = False                             # it was on its way to the other end
        self._side = 1.0                              # where to look first
        self._arrived: Optional[float] = None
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
        if not full or len(walking) < 2:
            return
        middle = float(np.median(walking))
        dt = t - self._t_players
        if self.players is None or dt > 3:
            self.players = middle
        else:
            self.players += (1 - math.exp(-dt / self.c.players_smooth_s)) * (middle - self.players)
        self._t_players = t

    def update(self, now: float, pan: float, ball: Optional[Track], fresh: bool = True) -> Command:
        c, m = self.c, self.m
        dt = 0.0 if self._t is None else min(now - self._t, 0.2)
        self._t = now
        players = self.players if now - self._t_players < 1.0 else None
        running = min(abs(self._rate) / c.run_dps, 1.0)
        gain, why = c.gain, "nothing"
        aim = pan
        if fresh and ball is not None:
            here, _, v = ball.at(now)
            b = here + v * c.lead_s
            zone = c.ball_zone * self.half
            aim, why = b, "ball"
            if players is not None:
                aim = min(max(b + c.players * (players - b), b - zone), b + zone)
            # The longer it is out of sight, the more the players count.
            trust = min(max(1 - (now - ball.seen - 0.3) / 0.6, 0.0), 1.0)
            if players is not None:
                aim = players + trust * (aim - players)
            if trust > 0.5 and abs(b - pan) > c.edge * self.half:
                gain = c.edge_gain
        elif fresh and players is not None:
            aim, why = players, "players"
        if why != "nothing" or not fresh:
            self._t_play, self._arrived, self._ends = now, None, 0
            self._side = math.copysign(1.0, self._rate if running == 1.0 else aim - pan)
            self._ran = running == 1.0
        elif now - self._t_play > (c.search_run_s if self._ran else c.search_after_s):
            resting = self._ends >= c.search_turns
            aim, why = 0.0 if resting else self._side * c.search_deg, "search"
            if abs(aim - pan) < c.start * self.half:
                self._arrived = self._arrived or now
                if now - self._arrived > (c.rest_s if resting else c.search_wait_s):
                    self._side, self._arrived = -self._side, None
                    self._ends = 0 if resting else self._ends + 1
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
        if why == "nothing":
            self.turning = False
        elif abs(off) > c.start * self.half:
            self.turning = True
        elif abs(off) < c.stop * self.half and abs(self._rate) < 4:
            self.turning = False

        want = 0.0
        if self.turning:
            # never faster than it can still stop at the aim
            back = math.copysign(min(gain * abs(off), math.sqrt(1.4 * m.max_accel_dps2 * abs(off))), off)
            want = min(max(follow + back, -m.max_speed_dps), m.max_speed_dps)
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
