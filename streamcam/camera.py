"""
camera.py

Pictures in, turning speed out. `see` takes a picture (or finds, in the
simulation) and may be slow; `control` is quick and runs about 30 times a
second, also between pictures.
"""

from __future__ import annotations

import math
import threading
from collections import deque
from typing import List, Optional, Sequence, Tuple

import numpy as np

from rebounder.detector import BallNet, ObstacleNet
from rebounder.tracker import Detection

from .config import Config
from .director import Command, Director
from .track import BallPicker
from .view import View


class PeopleNet(ObstacleNet):
    CLASSES = [0]


class StreamCamera:
    def __init__(self, cfg: Config, detect: bool = True):
        self.cfg = cfg
        self.view = View(cfg.view)
        self.picker = BallPicker(cfg.track)
        self.director = Director(cfg.director, cfg.motor, self.view.half_deg)
        self.ball_net = BallNet(cfg.detector) if detect else None
        self.people_net = PeopleNet(cfg.detector) if detect else None
        self.finds: List[Detection] = []              # last picture, for drawing
        self.people: List[Tuple[float, float, float, float]] = []
        self.pan = 0.0
        self._sent: deque = deque([(-math.inf, 0.0)])  # commanded speeds, for the motor's delay
        self._pans: deque = deque(maxlen=120)          # (t, pan)
        self._t: Optional[float] = None
        self._t_seen = -math.inf
        self._frame = 0
        self._lock = threading.Lock()

    # -- slow side: pictures ---------------------------------------------------
    def pan_at(self, t: float) -> float:
        with self._lock:
            if not self._pans:
                return self.pan
            ts, ps = zip(*self._pans)
        return float(np.interp(t, ts, ps))

    def expect(self, t: float) -> Optional[Tuple[float, float, float]]:
        """Where to look for the ball in a picture taken at t: pixel and size. None: everywhere."""
        b = self.picker.ball
        if b is None or t - b.seen > 0.25 or self._frame % self.cfg.track.search_every == 0:
            return None
        az, el, _ = b.at(t)
        u, v = self.view.pixel(az, el, self.pan_at(t))
        return (u, v, b.r) if 0 <= u < self.view.w and 0 <= v < self.view.h else None

    def see(self, t: float, picture: np.ndarray) -> None:
        """t: when the picture was taken, on the clock that `control` uses."""
        expect = self.expect(t)
        finds = self.ball_net.detect(picture, expect=expect)
        people = None
        if self._frame % self.cfg.track.people_every == 0:
            people = self.people_net.detect(picture)
        self.take(t, finds, people, expect)

    def take(self, t: float, finds: Sequence[Detection],
             people: Optional[Sequence[Tuple[float, float, float, float]]] = None,
             expect: Optional[Tuple[float, float, float]] = None) -> None:
        pan = self.pan_at(t)
        v = self.view
        # What was searched: the whole picture, or BallNet's window
        side = BallNet.WINDOW / 2 - 10

        def looked(az: float, el: float) -> bool:
            u, w = v.pixel(az, el, pan)
            if expect is not None and max(abs(u - expect[0]), abs(w - expect[1])) > side:
                return False
            return 0 <= u < v.w and 0 <= w < v.h

        with self._lock:
            self.picker.observe(t, [(*v.direction(d.u, d.v, pan), d.r) for d in finds], looked)
            self.finds = list(finds)
            if people is not None:
                self.people = list(people)
                self.director.see_players(t, [v.direction((a + c) / 2, d, pan) for a, b, c, d in people])
            self._t_seen = t
            self._frame += 1

    # -- quick side: the motor -------------------------------------------------
    def control(self, now: float, measured_pan: Optional[float] = None) -> Command:
        """
        The speed to turn at from now on. measured_pan: from an encoder if there
        is one; without it the speeds sent so far are added up.
        """
        with self._lock:
            if measured_pan is not None:
                self.pan = measured_pan
            elif self._t is not None:
                self.pan += self._turned(self._t, now)
            self._t = now
            self._pans.append((now, self.pan))
            fresh = now - self._t_seen < self.cfg.director.blind_s
            cmd = self.director.update(now, self.pan, self.picker.ball, fresh)
            self._sent.append((now, cmd.speed_dps))
            return cmd

    def _turned(self, t0: float, t1: float) -> float:
        """Degrees turned from t0 to t1. A command counts from delay_s after it was sent."""
        late = self.cfg.motor.delay_s
        while len(self._sent) > 1 and self._sent[1][0] + late <= t0:
            self._sent.popleft()
        total = 0.0
        for i, (s, speed) in enumerate(self._sent):
            end = self._sent[i + 1][0] + late if i + 1 < len(self._sent) else math.inf
            total += speed * max(0.0, min(end, t1) - max(s + late, t0))
        return total
