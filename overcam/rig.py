"""
rig.py

Four cables, each from a winch over a pulley high up in a corner to the camera.
Where the camera is follows from the cable lengths, and the other way round.

Three lengths would fix the position, so with four the cables can also pull
against each other. That share does not move the camera: it is the preload that
keeps every cable tight, and it is controlled separately.
Cables are straight lines here: a few grams per metre hardly sag.
"""

from __future__ import annotations

import math
from typing import Tuple

import numpy as np

from .config import RigConfig

G = 9.81


class Rig:
    def __init__(self, cfg: RigConfig):
        self.c = cfg
        self.a = np.asarray(cfg.anchors, float)
        self.low, self.high = np.asarray(cfg.low, float), np.asarray(cfg.high, float)

    def lines(self, p) -> Tuple[np.ndarray, np.ndarray]:
        """Lengths, and directions from the camera to the pulleys (4 x 3)."""
        d = self.a - p
        n = np.sqrt((d * d).sum(1))
        return n, d / n[:, None]

    @staticmethod
    def inner(u: np.ndarray) -> np.ndarray:
        """The pull in each cable, together of length 1, that leaves the camera where it is."""
        n = np.array([np.linalg.det(np.delete(u, i, 0)) * (-1) ** i for i in range(4)])
        n /= np.linalg.norm(n)
        return n if n.sum() > 0 else -n

    def tensions(self, p, accel=(0.0, 0.0, 0.0)) -> np.ndarray:
        """
        Pull in each cable to hold the camera at p, or to accelerate it: as near to
        the preload as weight and limits allow. ValueError if no pull does it.
        """
        c = self.c
        _, u = self.lines(p)
        force = c.mass_kg * (np.asarray(accel, float) + (0, 0, G))
        n = self.inner(u)
        base = np.linalg.lstsq(u.T, force, rcond=None)[0]
        base -= n * (n @ base)
        lo, hi = -math.inf, math.inf
        for b, k in zip(base, n):
            if abs(k) < 1e-9:
                if not c.min_tension <= b <= c.max_tension:
                    raise ValueError("cable limits")
                continue
            ends = sorted(((c.min_tension - b) / k, (c.max_tension - b) / k))
            lo, hi = max(lo, ends[0]), min(hi, ends[1])
        if lo > hi:
            raise ValueError(f"the cables cannot hold the camera at {np.round(p, 1)}: tensions out of range")
        return base + n * min(max(c.preload * n.sum(), lo), hi)

    def paid_out(self, p, tension) -> np.ndarray:
        """What the winches have let out: shorter than the cable, which stretches."""
        return self.lines(p)[0] / (1 + np.asarray(tension) / self.c.stiffness_n)

    def locate(self, paid_out, tension, guess) -> np.ndarray:
        """Where the camera is, from the winch encoders and the measured pull."""
        length = np.asarray(paid_out) * (1 + np.asarray(tension) / self.c.stiffness_n)
        p = np.array(guess, float)
        for _ in range(20):
            n, u = self.lines(p)
            step = np.linalg.lstsq(-u, length - n, rcond=None)[0]
            p += step
            if step @ step < 1e-12:
                break
        return p

    def line_speeds(self, p, velocity, tension, wanted) -> np.ndarray:
        """
        Winch speeds, + lets cable out, for the camera at p to move with `velocity`.
        A cable that pulls harder than wanted gives way a little. That keeps the
        preload even and takes the bounce out of the springy cables.
        """
        _, u = self.lines(p)
        s = -u @ velocity + self.c.tension_gain * (np.asarray(tension) - wanted)
        return s * min(1.0, self.c.max_line_speed / max(np.abs(s).max(), 1e-9))

    def clip(self, p) -> np.ndarray:
        return np.clip(p, self.low, self.high)

    def check(self) -> None:
        """Can the cables hold and accelerate the camera everywhere in its box? ValueError if not."""
        if self.high[2] >= self.a[:, 2].min():
            raise ValueError("rig.high reaches up to the pulleys")
        a = self.c.max_accel
        for x in np.linspace(self.low[0], self.high[0], 7):
            for y in np.linspace(self.low[1], self.high[1], 5):
                for z in (self.low[2], self.high[2]):
                    for way in ((0, 0, 0), (a, 0, 0), (-a, 0, 0), (0, a, 0), (0, -a, 0), (0, 0, a), (0, 0, -a)):
                        self.tensions((x, y, z), way)


class Glide:
    """
    Moves a point to a goal that may change at any time: gentle start, gentle stop, no overshoot.
    With a box, it is always slow enough to stop before the box ends, whatever the goal does.
    """

    def __init__(self, p, speed: float, accel: float, gain: float, ease_s: float, box=None):
        self.p, self.v, self.a, self.box = np.array(p, float), np.zeros(3), np.zeros(3), box
        self.speed, self.accel, self.gain, self.ease = speed, accel, gain, ease_s

    def step(self, goal, dt: float) -> None:
        if dt <= 0:
            return
        want = np.zeros(3)
        if goal is not None:
            off = np.asarray(goal, float) - self.p
            d = float(np.linalg.norm(off))
            if d > 1e-6:
                want = off / d * min(self.speed, self.gain * d, math.sqrt(0.9 * self.accel * d))
        a = 2 * (want - self.v) / self.ease
        brake = np.zeros(3)
        if self.box is not None:
            # What it takes to stop at the side of the box it is moving to comes first.
            room = np.where(self.v > 0, self.box[1] - self.p, self.p - self.box[0]) - np.abs(self.v) * self.ease
            need = self.v ** 2 / (2 * np.maximum(room, 1e-3))
            brake = np.where(need > 0.45 * self.accel, -np.sign(self.v) * np.minimum(1.3 * need, self.accel), 0.0)
            a = np.where(brake != 0, 0.0, a)
            brake *= min(1.0, self.accel / max(float(np.linalg.norm(brake)), 1e-9))
        left = math.sqrt(max(self.accel ** 2 - float(brake @ brake), 0.0))
        a = brake + a * min(1.0, left / max(float(np.linalg.norm(a)), 1e-9))
        self.a += (1 - math.exp(-2 * dt / self.ease)) * (a - self.a)
        self.v = self.v + self.a * dt
        self.p = self.p + self.v * dt
