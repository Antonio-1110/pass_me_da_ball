"""
camera.py

Pictures and sensors in, winch and gimbal speeds out. `see` takes a picture and
may be slow; `control` is quick and runs about 50 times a second.
"""

from __future__ import annotations

import math
import threading
from collections import deque
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np

from rebounder.detector import BallNet
from rebounder.tracker import Detection
from streamcam.camera import PeopleNet
from streamcam.track import BallPicker, Track

from .config import Config
from .director import Director, Order
from .rail import Rail
from .rig import Glide, Rig
from .view import BALL_R, Pose, View, direction, floor, ray


@dataclass
class Sensors:
    """What the hardware measures."""
    paid_out: np.ndarray             # cable let out by each winch, m
    tension: np.ndarray              # pull in each cable, N
    pan: float                       # gimbal, deg
    tilt: float


@dataclass
class Command:
    t: float
    line_speeds: np.ndarray          # m/s for each winch, + lets cable out
    pan_dps: float                   # + turns right
    tilt_dps: float                  # + looks further down
    state: str                       # "right", "to right", "left", "to left", "half court", "to half court", "stopped"
    why: str                         # "ball", "players", "search", "nothing", or "fault: ..."
    eye: np.ndarray                  # where the camera is, as far as known


class OverheadCamera:
    def __init__(self, cfg: Config, detect: bool = True):
        self.cfg = cfg
        self.view = View(cfg.view)
        self.rig = Rig(cfg.rig)
        self.rig.check()
        c = cfg.director
        if c.style not in ("side", "above"):
            raise ValueError(f'director.style is "side" or "above", not "{c.style}"')
        self.rail = Rail(c, cfg.court.length, cfg.rig, cfg.gimbal)
        for q in np.linspace(-1, 1, 41):
            if not np.allclose(self.rail.eye(q), self.rig.clip(self.rail.eye(q))):
                raise ValueError("the stations and the way between them must be inside the box the camera may fly in")
        self.picker = BallPicker(cfg.track)
        self.director = Director(c, cfg.court)
        self.ball_net = BallNet(cfg.detector) if detect else None
        self.people_net = PeopleNet(cfg.detector) if detect else None
        self.finds: List[Detection] = []              # last picture, for drawing
        self.people: List[Tuple[float, float, float, float]] = []
        self.order: Optional[Order] = None
        self.fault: Optional[str] = None
        self.on: Optional[Glide] = None               # where on the rail it should be now
        self.looks: Optional[Glide] = None            # the same for where it looks
        self.off: Optional[Glide] = None              # and how far next to it: only when it was not hung up there
        self.off_look: Optional[Glide] = None
        self.path: Optional[np.ndarray] = None        # so it should hang here
        self._poses: deque = deque(maxlen=150)        # (t, x, y, z, pan, tilt)
        self._track_eye: Optional[np.ndarray] = None  # the tracks' directions are from here
        self._rates = np.zeros(2)
        self._look: Optional[np.ndarray] = None       # where the gimbal should point
        self._t: Optional[float] = None
        self._t_seen = -math.inf
        self._frame = 0
        self._lock = threading.Lock()

    # -- slow side: pictures ---------------------------------------------------
    def pose_at(self, t: float) -> Optional[Pose]:
        with self._lock:
            if not self._poses:
                return None
            q = np.array(self._poses)
        z = [float(np.interp(t, q[:, 0], q[:, i])) for i in range(1, 6)]
        return Pose(np.array(z[:3]), z[3], z[4])

    def _ball_point(self, eye: np.ndarray, k: Track, az: float, el: float) -> np.ndarray:
        """Where a track is: as far away as its size says, but not under the floor."""
        far = BALL_R * self.view.f / max(k.r, 0.5)
        ground = floor(eye, az, el, BALL_R)
        if ground is not None:
            d = float(np.linalg.norm(ground - eye))
            far = d if k.spare else min(far, d)
        return eye + ray(az, el) * far

    def _move_tracks(self, eye: np.ndarray) -> None:
        """
        The camera flew on since the last picture: the same balls are now in other directions.
        What may be lying on the floor is taken to lie there. Its size is too rough: with that alone a
        spare ball would seem to move whenever the camera does.
        """
        old, self._track_eye = self._track_eye, eye.copy()
        if old is None or np.linalg.norm(eye - old) < 1e-3:
            return
        for k in self.picker.tracks:
            p, ground = self._ball_point(old, k, *k.x[0]), floor(old, *k.x[0], BALL_R)
            if ground is not None and np.linalg.norm(ground - old) < 1.4 * np.linalg.norm(p - old):
                p = ground
            az, el, _ = direction(eye, p)
            shift = np.array([az, el]) - k.x[0]
            k.x[0] += shift
            k.path = deque((t, a + shift[0], e + shift[1]) for t, a, e in k.path)

    def expect(self, t: float) -> Optional[Tuple[float, float, float]]:
        """Where to look for the ball in a picture taken at t: pixel and size. None: everywhere."""
        b, pose = self.picker.ball, self.pose_at(t)
        if b is None or pose is None or t - b.seen > 0.25 or self._frame % self.cfg.track.search_every == 0:
            return None
        az, el, _ = direction(pose.eye, self._ball_point(self._track_eye, b, *b.at(t)[:2]))
        u, v = self.view.pixel(az, el, pose.pan, pose.tilt)
        return (u, v, b.r) if self.view.inside(u, v) else None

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
        pose, v = self.pose_at(t), self.view
        if pose is None:
            return
        at = (pose.pan, pose.tilt)
        side = BallNet.WINDOW / 2 - 10                # what was searched: everything, or BallNet's window

        def looked(az: float, el: float) -> bool:
            u, w = v.pixel(az, el, *at)
            if expect is not None and max(abs(u - expect[0]), abs(w - expect[1])) > side:
                return False
            return v.inside(u, w)

        def possible(d: Detection) -> bool:
            """Could this be the game ball, judging by its size and by where it would lie on the floor?"""
            far = v.ball_distance(d.u, d.v, d.r)
            ground = floor(pose.eye, *v.direction(d.u, d.v, *at))
            if ground is None or far < 1.5:           # so big that it would touch the camera
                return ground is None and far >= 1.5
            lies = far * 1.25 / np.linalg.norm(ground - pose.eye)
            if lies > 1.75:                           # too small for a ball even on the floor
                return False
            c = self.cfg.court                        # on the floor next to the court: a spare one
            beside = max(-ground[0], ground[0] - c.length, -ground[1], ground[1] - c.width) > c.margin
            return not (beside and lies > 1)

        with self._lock:
            self._move_tracks(pose.eye)
            self.finds = [d for d in finds if possible(d)]
            self.picker.observe(t, [(*v.direction(d.u, d.v, *at), d.r) for d in self.finds], looked)
            if people is not None:
                self.people = list(people)
                feet = [floor(pose.eye, *v.direction((a + c) / 2, d, *at)) for a, b, c, d in people if d < v.h - 3]
                self.director.see_players(t, [p for p in feet if p is not None])
            self._t_seen = t
            self._frame += 1

    # -- quick side: the motors ------------------------------------------------
    def control(self, now: float, s: Sensors) -> Command:
        with self._lock:
            return self._control(now, s)

    def _control(self, now: float, s: Sensors) -> Command:
        cfg, r = self.cfg, self.cfg.rig
        dt = 0.0 if self._t is None else min(now - self._t, 0.1)
        self._t = now
        tension = np.asarray(s.tension, float)
        if not all(np.isfinite(q).all() for q in (s.paid_out, tension, s.pan, s.tilt)):
            return self._stop(now, "a sensor gives no number")
        eye = self.rig.locate(s.paid_out, tension, self.rail.mid if self.path is None else self.path)
        if self.on is None:
            self._join(eye, s)
        self._poses.append((now, *eye, s.pan, s.tilt))
        if tension.max() > 1.25 * r.max_tension:
            return self._stop(now, "a cable pulls too hard")
        if tension.min() < 0.2 * r.min_tension:
            return self._stop(now, "a cable is slack")
        if np.linalg.norm(eye - self.path) > r.max_off_m:
            return self._stop(now, "the camera is not where it should be")
        if self.fault:
            return self._stop(now, self.fault)

        order = self.order = self._direct(now)
        self.off.step(np.zeros(3) if order.to is not None else None, dt)
        self.off_look.step(np.zeros(3) if order.to is not None else None, dt)
        joined = np.linalg.norm(self.off.p) < 0.05
        for g in (self.on, self.looks):
            g.step((order.to, 0.0, 0.0) if order.to is not None and joined else None, dt)
        q, dq, ddq = self.on.p[0], self.on.v[0], self.on.a[0]
        velocity, accel = self.rail.flight(q, dq, ddq)
        self.path = self.rail.eye(q) + self.off.p
        wanted = self.rig.tensions(self.path, accel + self.off.a)
        # Where the winches would have the camera if the cables pulled as planned. Correcting the measured
        # place instead would chase the bounce of the cables, late, and make it grow.
        wound = self.rig.locate(s.paid_out, wanted, eye)
        velocity = velocity + self.off.v + r.hold_gain * (self.path - wound)
        lines = self.rig.line_speeds(eye, velocity, tension, wanted)
        pan, tilt = self._gimbal(self.rail.look(self.looks.p[0]) + self.off_look.p[:2], s, dt)
        return Command(now, lines, pan, tilt, order.state, order.why, eye)

    def _join(self, eye: np.ndarray, s: Sensors) -> None:
        """Start from where the camera hangs: straight to the nearest place on the rail first."""
        r, c = self.cfg.rig, self.cfg.director
        q = self.rail.nearest(eye)
        self.on = Glide((q, 0, 0), self.rail.speed, self.rail.accel, c.gain, c.ease_s)
        self.looks = Glide((q, 0, 0), self.rail.turn_speed, self.rail.turn_accel, c.gain, c.ease_s)
        self.off = Glide(eye - self.rail.eye(q), r.max_speed / 2, r.max_accel / 2, r.gain, r.ease_s)
        self.off_look = Glide((*((s.pan, s.tilt) - self.rail.look(q)), 0.0), c.turn_speed / 2, c.turn_accel / 2, r.gain,
                              c.ease_s)
        self.path = eye

    def _direct(self, now: float) -> Order:
        b, x, trust = self.picker.ball, None, 0.0
        if b is not None:
            way = b.at(now)[:2]
            # Where on the court: as if it were dribbled. Its size in the picture is too rough for this, and
            # a shot only comes out too far on the side of the rim.
            p = floor(self._track_eye, *way, 0.9)
            x = (self._ball_point(self._track_eye, b, *way) if p is None else p)[0]
            x = float(min(max(x, 0.0), self.cfg.court.length))
            trust = min(max(1 - (now - b.seen - 0.3) / 0.6, 0.0), 1.0)
        return self.director.update(now, self.on.p[0], x, trust, now - self._t_seen < self.cfg.director.blind_s)

    def _gimbal(self, look: np.ndarray, s: Sensors, dt: float) -> Tuple[float, float]:
        g = self.cfg.gimbal
        look = np.array([min(max(look[0], -g.max_pan), g.max_pan), min(max(look[1], g.min_tilt), g.max_tilt)])
        moves = np.zeros(2) if self._look is None or dt <= 0 else (look - self._look) / dt
        self._look = look
        want = np.clip(moves + g.gain * (look - (s.pan, s.tilt)), -g.max_speed_dps, g.max_speed_dps)
        step = g.max_accel_dps2 * dt
        self._rates = self._rates + np.clip(want - self._rates, -step, step)
        return float(self._rates[0]), float(self._rates[1])

    def _stop(self, now: float, why: str) -> Command:
        """Winches stand still from here on. Only `reset` ends this."""
        self.fault = why
        self._rates = np.zeros(2)
        eye = self.path if self.path is not None else np.full(3, math.nan)
        return Command(now, np.zeros(4), 0.0, 0.0, "stopped", "fault: " + why, eye)

    def reset(self) -> None:
        """Somebody has looked at the rig and it is fine: go on from where the camera hangs."""
        with self._lock:
            self.fault = self.on = self.path = self._look = None
