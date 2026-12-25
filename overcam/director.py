"""
director.py

What to show: where the camera should hang and which point it should look at.

Viewers want a picture that stands still. So there is one fixed picture for each
half of the court. The camera flies to the other one, once, when play is on its
way there. In between it hangs still, and turns only if the ball would go out of
the picture. Because the camera always stays over the same side of the court,
left stays left when play changes ends.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

import numpy as np

from .config import CourtConfig, DirectorConfig, GimbalConfig
from .view import View, direction, floor

HALVES = {1: "right", -1: "left", 0: "wide"}


@dataclass
class Shot:
    eye: Optional[np.ndarray]        # None: stop where you are
    aim: Optional[np.ndarray]
    view: str                        # "right", "left" or "wide"
    why: str                         # "ball", "players", "search" or "nothing"


class Smooth:
    """A value that jumps about a little, and how fast it changes."""

    def __init__(self, over_s: float):
        self.s, self.x, self.v, self.t = over_s, 0.0, 0.0, -math.inf

    def add(self, t: float, x: float) -> float:
        dt = t - self.t
        self.t = t
        if dt > 1:
            self.x, self.v = x, 0.0
        elif dt > 0:
            k = 1 - math.exp(-dt / self.s)
            step = k * (x - self.x)
            self.x += step
            self.v += k * (step / dt - self.v)
        return self.x


class Director:
    def __init__(self, cfg: DirectorConfig, court: CourtConfig, gimbal: GimbalConfig, view: View):
        self.c, self.court, self.g, self.view = cfg, court, gimbal, view
        self.half = 0
        self.players: Optional[float] = None          # middle of the players along the court
        self._t_players = -math.inf
        self.play: Optional[float] = None
        self.drift = 0.0
        self._play, self._ball = Smooth(cfg.side_s), Smooth(cfg.side_s)
        self._t_half = -math.inf
        self._t_play = 0.0
        self._ran = False                             # play was on its way to the other half
        self._crossed = False                         # gone there after it
        self._aim: Optional[np.ndarray] = None        # moved away from the usual view for the ball
        self._t_out = -math.inf

    def shot(self, half: int) -> Tuple[np.ndarray, np.ndarray]:
        if half == 0:
            return np.array(self.c.wide_eye, float), np.array(self.c.wide_aim, float)
        eye, aim = np.array(self.c.eye, float), np.array(self.c.aim, float)
        if half < 0:
            eye[0], aim[0] = self.court.length - eye[0], self.court.length - aim[0]
        return eye, aim

    def see_players(self, t: float, feet: Sequence[np.ndarray]) -> None:
        """feet: where people stand. Everybody who is not on the court is left out."""
        m = self.court.margin
        x = [p[0] for p in feet if -m < p[0] < self.court.length + m and -m < p[1] < self.court.width + m]
        if len(x) < self.c.min_players:
            return
        middle, dt = float(np.median(x)), t - self._t_players
        if self.players is None or dt > 3:
            self.players = middle
        else:
            self.players += (1 - math.exp(-dt / self.c.players_smooth_s)) * (middle - self.players)
        self._t_players = t

    def leaving(self) -> bool:
        return self.half * self.drift < -self.c.leave_mps

    def _choose(self, play: float, ball: Optional[float], now: float) -> None:
        """Which half to show. play: middle of the players, or the ball if they can't be seen."""
        c, mid = self.c, self.court.length / 2
        self.play, self.drift = self._play.add(now, play), self._play.v
        if ball is not None:
            self._ball.add(now, ball)
        if self.half == 0:
            self.half, self._t_half = (1 if self.play > mid else -1), now
        elif now - self._t_half > c.settle_s:
            there = self.play + c.ahead_s * self.drift
            gone = self.leaving() and self.half * (there - mid) < 0
            if ball is not None and self.half * self._ball.v < -c.leave_mps:
                there = self._ball.x + c.ball_ahead_s * self._ball.v
                gone |= self.half * (there - mid) < -c.ball_past_m
            if gone:
                self.half, self._t_half = -self.half, now

    def update(self, now: float, eye: np.ndarray, ball: Optional[Tuple[float, float]], ball_x: Optional[float],
               trust: float = 1.0, fresh: bool = True) -> Shot:
        """
        eye: where the camera is. ball: its direction from there. ball_x: how far along the court it is.
        trust: 1 just seen, falls to 0 when it has been out of sight for long.
        """
        c = self.c
        if not fresh:
            self._t_play = now
            return Shot(None, None, HALVES[self.half], "nothing")
        players = self.players if now - self._t_players < 1.0 else None
        if ball is not None and players is not None and abs(ball_x - players) > c.near_m:
            ball = None                               # so far from everybody: not the game ball
        if ball is None and players is None:
            return self._search(now)
        self._t_play, self._crossed = now, False
        play = ball_x if players is None else players
        self._choose(play, ball_x if ball is not None and trust > 0.5 else None, now)
        to, home = self.shot(self.half)
        aim = home
        self._ran = self.leaving()
        if ball is not None and trust > 0.5:
            aim = self._keep(now, eye, to, home, ball)
        elif self._aim is not None:
            aim = self._aim                           # it was last seen out there
            if now - self._t_out > 2 * c.back_s:
                self._aim = None
        return Shot(to, aim, HALVES[self.half], "ball" if ball is not None else "players")

    def _keep(self, now: float, eye, to, home, ball) -> np.ndarray:
        c = self.c
        if np.linalg.norm(to - eye) > 1.5 or self.half * self.drift < -c.follow_mps:
            self._aim, self._t_out = None, -math.inf
            return self._shift(eye, home, ball, c.travel_zone)
        held = home if self._aim is None else self._aim
        if self._off(eye, held, ball) > c.zone:
            self._aim = held = self._shift(eye, held, ball, c.inner)
        if self._off(eye, home, ball) > 0.9 * c.zone:
            self._t_out = now
        elif now - self._t_out > c.back_s:
            self._aim, held = None, home
        return held

    def _off(self, eye, aim, ball) -> float:
        az, el, _ = direction(eye, aim)
        return max(map(abs, self.view.share(*ball, az, -el)))

    def _shift(self, eye, aim, ball, zone: float) -> np.ndarray:
        """The point nearest to `aim` that has the ball within `zone` when the camera looks at it."""
        az, el, far = direction(eye, aim)
        pan, tilt = az, -el
        for _ in range(3):
            x, y = self.view.share(*ball, pan, tilt)
            if max(abs(x), abs(y)) > 1.5:             # way out: straight to it, then fine
                pan, tilt = ball[0], -ball[1]
                x, y = self.view.share(az, el, pan, tilt)
                x, y = -max(min(x, zone), -zone), -max(min(y, zone), -zone)
                pan += self.view.half_w * -x
                tilt += self.view.half_h * -y
                continue
            pan += self.view.half_w * (x - max(min(x, zone), -zone))
            tilt += self.view.half_h * (y - max(min(y, zone), -zone))
        tilt = min(max(tilt, max(self.g.min_tilt, 8.0)), self.g.max_tilt)
        p = floor(eye, pan, -tilt, aim[2])
        return aim if p is None else p

    def _search(self, now: float) -> Shot:
        """
        The picture shows a whole half, so if nobody is there they are in the other one.
        After that the wide picture, then each half once, then wait at the wide one.
        """
        c, gone = self.c, now - self._t_play
        self._aim = None
        if self.half and not self._crossed and gone > (0.0 if self._ran else c.empty_s):
            self.half, self._t_half, self._crossed = -self.half, now, True
        if self._crossed:
            gone -= c.cross_s
        if gone < c.lost_s:
            half = self.half
        else:
            k = int(((gone - c.lost_s) % (3 * c.look_s + c.rest_s)) // c.look_s)
            half = {1: 1, 2: -1}.get(k, 0)
            self.half, self._t_half = 0, -math.inf
        return Shot(*self.shot(half), HALVES[half], "search")
