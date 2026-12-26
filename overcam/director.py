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
    look: Optional[Tuple[float, float]] = None        # pan and tilt, while it turns round: instead of `aim`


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
        self.players_y = court.width / 2
        self._sway = Smooth(cfg.sway_s)
        self._y = court.width / 2                     # "above": where across the court it hangs
        self._swaying = False
        self.play: Optional[float] = None
        self.drift = 0.0
        self._play, self._ball = Smooth(cfg.side_s), Smooth(cfg.side_s)
        self._t_half = -math.inf
        self._t_play = 0.0
        self._ran = False                             # play was on its way to the other half
        self._crossed = False                         # gone there after it
        self._aim: Optional[np.ndarray] = None        # moved away from the usual view for the ball
        self._t_out = -math.inf
        self._t_right = -math.inf                     # last time players were not clearly in the half that isn't shown

    def shot(self, half: int) -> Tuple[np.ndarray, np.ndarray]:
        c, above = self.c, self.c.style == "above"
        if half == 0:
            return tuple(np.array(p, float) for p in c.wide())
        eye, aim = np.array(c.above_eye if above else c.eye, float), np.array(c.above_aim if above else c.aim, float)
        if half < 0:
            eye[0], aim[0] = self.court.length - eye[0], self.court.length - aim[0]
        return eye, aim

    def see_players(self, t: float, feet: Sequence[np.ndarray]) -> None:
        """feet: where people stand. Everybody who is not on the court is left out."""
        m = self.court.margin
        on = [p for p in feet if -m < p[0] < self.court.length + m and -m < p[1] < self.court.width + m]
        if len(on) < self.c.min_players:
            return
        x, self.players_y = [p[0] for p in on], float(np.median([p[1] for p in on]))
        middle, dt = float(np.median(x)), t - self._t_players
        if self.players is None or dt > 3:
            self.players = middle
        else:
            self.players += (1 - math.exp(-dt / self.c.players_smooth_s)) * (middle - self.players)
        self._t_players = t

    def leaving(self) -> bool:
        return self.half * self.drift < -self.c.leave_mps

    def _choose(self, play: float, ball: Optional[float], now: float, sure: bool) -> None:
        """Which half to show. play: middle of the players (sure), or the ball if they can't be seen."""
        c, mid = self.c, self.court.length / 2
        self.play, self.drift = self._play.add(now, play), self._play.v
        if ball is not None:
            self._ball.add(now, ball)
        side = self.half * (self.play - mid)          # how far play is on the side that is shown
        if not (sure and side < -c.wrong_m and self.half * self.drift < c.leave_mps):
            self._t_right = now
        if self.half == 0:
            self.half = 1 if self.play > mid else -1  # a guess, so it may change its mind sooner
            self._t_half = now - c.settle_s + c.first_s
        elif now - self._t_right > c.wrong_s:         # everybody is in the other half and stays there
            self.half, self._t_half, self._t_right = -self.half, now, now
        elif now - self._t_half > c.settle_s:
            there = self.play + c.ahead_s * self.drift
            gone = self.leaving() and self.half * (there - mid) < 0
            # Not when all players are far inside this half and stay: then something else was taken for the ball.
            stay = sure and side > c.stay_m and not self.leaving()
            if ball is not None and not stay and self.half * self._ball.v < -c.leave_mps:
                there = self._ball.x + c.ball_ahead_s * self._ball.v
                gone |= self.half * (there - mid) < -c.ball_past_m
            if gone:
                self.half, self._t_half = -self.half, now

    def update(self, now: float, eye: np.ndarray, ball: Optional[Tuple[float, float]],
               ball_at: Optional[Tuple[float, float]],
               trust: float = 1.0, fresh: bool = True) -> Shot:
        """
        eye: where the camera is. ball: its direction from there. ball_at: where on the court it is, x and y.
        trust: 1 just seen, falls to 0 when it has been out of sight for long.
        """
        c, ball_x = self.c, None if ball_at is None else ball_at[0]
        if not fresh:
            self._t_play = now
            return Shot(None, None, HALVES[self.half], "nothing")
        players = self.players if now - self._t_players < 1.0 else None
        if ball is not None and players is not None and abs(ball_x - players) > c.near_m:
            ball = None                               # so far from everybody: not the game ball
        if ball is None and players is None:
            to = self.shot(self.half)[0]
            if self.half and self._turning(eye, to):  # wait until it has seen the half it is turning to
                self._t_play = now
                return self._turn(eye, to, None, "search")
            return self._search(now)
        self._t_play, self._crossed = now, False
        play = ball_x if players is None else players
        self._choose(play, ball_x if ball is not None and trust > 0.5 else None, now, players is not None)
        to, home = self.shot(self.half)
        if c.style == "above":
            seen = ball if ball is not None and trust > 0.5 else None
            to, home = self._above(now, eye, to, home, None if seen is None else ball_at[1])
            if self._turning(eye, to):
                self._aim, self._t_out, self._ran = None, -math.inf, self.leaving()
                return self._turn(eye, to, seen, "ball" if ball is not None else "players")
        aim = home
        self._ran = self.leaving()
        if ball is not None and trust > 0.5:
            aim = self._keep(now, eye, to, home, ball)
        elif self._aim is not None:
            aim = self._aim                           # it was last seen out there
            if now - self._t_out > 2 * c.back_s:
                self._aim = None
        return Shot(to, aim, HALVES[self.half], "ball" if ball is not None else "players")

    def _turning(self, eye, to) -> bool:
        return self.c.style == "above" and abs(to[0] - eye[0]) > self.c.turned_m

    def _turn(self, eye, to, ball, why: str) -> Shot:
        """
        Round to the other end: out to the near side and with the far side in the picture, so that play passes in
        front of the camera and never under it.
        """
        c, home = self.c, self.shot(self.half)
        az, el, _ = direction(*home)
        look = (az, -el)
        if ball is not None and abs(ball[0]) < abs(az):    # not for one that is behind it: that way is the long way round
            look = self._angles(az, -el, ball, c.travel_zone)
        return Shot(np.array([to[0], c.turn_y, to[2]]), None, HALVES[self.half], why, look)

    def _above(self, now: float, eye, to, home, ball_y: Optional[float]) -> Tuple[np.ndarray, np.ndarray]:
        """Side to side with play."""
        c, mid = self.c, self.court.width / 2
        y = self._sway.add(now, self.players_y if ball_y is None else (self.players_y + ball_y) / 2)
        want = mid + min(max(c.sway * (y - mid), -c.sway_m), c.sway_m)
        # Once it moves it goes all the way, until play stays where it is.
        self._swaying = abs(want - self._y) > c.slack_m or self._swaying and abs(self._sway.v) > 0.3
        if self._swaying:
            self._y = want
        to, home = to.copy(), home.copy()
        to[1] = self._y
        home[1] += 0.5 * (self._y - mid)
        home[:2] += (eye - to)[:2]                    # the direction it looks in there, already on the way
        return to, home

    def _keep(self, now: float, eye, to, home, ball) -> np.ndarray:
        c = self.c
        if abs(to[0] - eye[0]) > 1.5 or self.half * self.drift < -c.follow_mps:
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
        az, el, _ = direction(eye, aim)
        pan, tilt = self._angles(az, -el, ball, zone)
        p = floor(eye, pan, -tilt, aim[2])
        return aim if p is None else p

    def _angles(self, pan: float, tilt: float, ball, zone: float) -> Tuple[float, float]:
        """The nearest pan and tilt that have the ball within `zone`."""
        az, el = pan, -tilt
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
        return min(max(pan, -self.g.max_pan), self.g.max_pan), min(max(tilt, self.g.min_tilt, 8.0), self.g.max_tilt)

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
