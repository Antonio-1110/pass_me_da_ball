"""
director.py

Which station the camera should be at. It is a state machine: the camera hangs
still at a station of the left half, of the right half or at half court, or it is
on its way to one. A half can have several stations: it is shown from the next one
each time play comes there, and when play stays there for long.

    left 1 -> left 2 -> ... -> left 1        while play stays in the left half
    right 1 -> right 2 -> ... -> right 1     while play stays in the right half
    left n <-> half court <-> right m        when play changes ends
    half court                               while play is held up there, at the start, and when nobody can be found

A flight from one half to the other goes over half court. When play runs through, the camera is already
told to fly on before it gets there, and doesn't stop.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Optional, Sequence

import numpy as np

from .config import CourtConfig, DirectorConfig
from .stations import Key


@dataclass
class Order:
    to: Optional[Key]                # half and number of the station. None: stop where you are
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
    def __init__(self, cfg: DirectorConfig, court: CourtConfig, count: Dict[int, int]):
        """count: how many stations each half has."""
        self.c, self.court, self.count = cfg, court, count
        self.half = 0
        self.number = {1: 0, -1: 0, 0: 0}             # the station in use of each half
        self._shown = 0                               # the half in use before
        self._t_still = 0.0                           # hanging at this station since
        self.players: Optional[float] = None          # middle of the players along the court
        self._t_players = -math.inf
        self.play: Optional[float] = None
        self.drift = 0.0
        self._play, self._ball = Smooth(cfg.side_s), Smooth(cfg.side_s)
        self._t_half = -math.inf
        self._t_play = 0.0
        self._t_held = -math.inf
        self._t_out = 0.0                             # last time play was close to half court, or this showed a half
        self._middle = False                          # at half court because play is there
        self._ran = False                             # play was on its way to the other half
        self._crossed = False                         # gone there after it
        self._stop, self._t_stop = 0, 0.0             # looking for play: which stop of the tour, and there since when
        self._t_right = -math.inf                     # last time players were not clearly in the half that isn't shown

    def see_players(self, t: float, feet: Sequence[np.ndarray]) -> None:
        """feet: where people stand. Everybody who is not on the court is left out."""
        m = self.court.margin
        on = [p for p in feet if -m < p[0] < self.court.length + m and -m < p[1] < self.court.width + m]
        if len(on) < self.c.min_players:
            return
        x = [p[0] for p in on]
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
        if not (abs(self.play - mid) < c.held_m and abs(self.drift) < c.held_mps):
            self._t_held = now                        # last time play was not held up at half court
        if self.half:
            self._t_out = now
        else:
            self._middle = True
            to = self._out(ball, now)
            if to:
                self.half, self._t_half, self._t_right = to, now, now
            return
        side = self.half * (self.play - mid)          # how far play is on the side that is shown
        if not (sure and side < -c.wrong_m and self.half * self.drift < c.leave_mps):
            self._t_right = now
        if now - self._t_held > c.held_s and now - self._t_half > c.first_s:
            self.half, self._middle = 0, True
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
            if gone:                                  # it may well be held up there, or turn back
                self.half, self._middle = 0, True

    def _out(self, ball: Optional[float], now: float) -> int:
        """At half court: the half that play clearly goes to, 0 as long as it doesn't."""
        c, mid = self.c, self.court.length / 2
        off = self.play - mid
        to = 1 if off > 0 else -1
        if abs(off) < c.out_now_m:
            self._t_out = now
        if now - self._t_out < c.out_s and (abs(off) < c.out_now_m or to * (off + c.ahead_s * self.drift) < c.out_m):
            return 0
        return 0 if ball is not None and to * (self._ball.x - mid) < 0 else to

    def update(self, now: float, at: Optional[Key], ball: Optional[float], trust: float = 1.0,
               fresh: bool = True) -> Order:
        """
        at: the station where the camera hangs, None while it flies. ball: how far along the court the ball is.
        trust: 1 just seen, falls to 0 when it has been out of sight for long.
        """
        if not fresh:
            self._t_play = now
            return Order(None, "nothing")
        players = self.players if now - self._t_players < 1.0 else None
        if ball is not None and players is not None and abs(ball - players) > self.c.near_m:
            ball = None                               # so far from everybody: not the game ball
        if ball is None and players is None:
            return self._order(self._search(now, at), at, now, "search")
        self._t_play, self._crossed, self._stop, self._t_stop = now, False, 0, now
        play = ball if players is None else players
        self._choose(play, ball if ball is not None and trust > 0.5 else None, now, players is not None)
        self._ran = self.leaving()
        return self._order(self.half, at, now, "ball" if ball is not None else "players")

    def _order(self, half: int, at: Optional[Key], now: float, why: str) -> Order:
        """Which station of that half."""
        c = self.c
        if half != self._shown:
            if at is not None and at[0] == self._shown:       # it has shown that one: the next time another one
                self._next(self._shown)
            self._shown = half
        if at != (half, self.number[half]):
            self._t_still = now
        elif half and why != "search" and c.rotate_s > 0 and now - self._t_still > c.rotate_s \
                and abs(self.drift) < c.calm_mps:
            self._next(half)
        return Order((half, self.number[half]), why)

    def _next(self, half: int) -> None:
        self.number[half] = (self.number[half] + 1) % self.count[half]

    def _search(self, now: float, at: Optional[Key]) -> int:
        """
        A station shows its whole half, so if nobody is there they are in the other one.
        After that half court, then each half once, then wait at half court.
        """
        c, seeing = self.c, None if at is None else at[0]
        if self.half and seeing != self.half:
            self._t_play = now                        # wait until it has seen the half it is flying to
        gone = now - self._t_play
        if self._middle and self.half == 0 and gone > c.empty_s:      # it left half court unseen
            self.half, self._middle = 1 if self.play + self.drift > self.court.length / 2 else -1, False
            self._t_half, self._crossed, self._t_play = now, False, now
            return self.half
        if self.half and not self._crossed and gone > (0.0 if self._ran else c.empty_s):
            self.half, self._t_half, self._crossed, self._t_play = -self.half, now, True, now
        elif self.half and gone >= c.lost_s:
            self.half, self._t_half, self._middle = 0, -math.inf, False
            self._stop, self._t_stop = 0, now
        if self.half:
            return self.half
        tour = ((0, c.look_s), (1, c.look_s), (-1, c.look_s), (0, c.rest_s))
        to, stay = tour[self._stop]
        if seeing != to:
            self._t_stop = now
        elif now - self._t_stop > stay:
            self._stop, self._t_stop = (self._stop + 1) % len(tour), now
        return tour[self._stop][0]
