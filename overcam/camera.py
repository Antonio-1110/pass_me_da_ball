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
from .director import Director, Shot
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
    view: str                        # "right", "left" or "wide"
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
        above = ("above_eye", "above_wide_eye") if c.style == "above" else ("eye", "wide_eye")
        for name in above:
            p = np.array(getattr(c, name), float)
            if not np.allclose(p, self.rig.clip(p)):
                raise ValueError(f"director.{name} is outside the box the camera may fly in")
        across = c.wide()[1][1] - c.wide()[0][1]
        if across < 2 or c.style == "side" and c.aim[1] - c.eye[1] < 2:
            raise ValueError("the camera has to look across the court: a point under it would make it spin around")
        self.picker = BallPicker(cfg.track)
        self.director = Director(cfg.director, cfg.court, cfg.gimbal, self.view)
        self.ball_net = BallNet(cfg.detector) if detect else None
        self.people_net = PeopleNet(cfg.detector) if detect else None
        self.finds: List[Detection] = []              # last picture, for drawing
        self.people: List[Tuple[float, float, float, float]] = []
        self.shot: Optional[Shot] = None
        self.fault: Optional[str] = None
        self.path: Optional[Glide] = None             # planned flight
        self.aim: Optional[Glide] = None              # the point it looks at
        self.angles: Optional[Glide] = None           # or, above the court, where it points
        self._poses: deque = deque(maxlen=150)        # (t, x, y, z, pan, tilt)
        self._track_eye: Optional[np.ndarray] = None  # the tracks' directions are from here
        self._rates = np.zeros(2)
        self._look: Optional[Tuple[float, float]] = None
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
        start = self.rig.clip(cfg.director.wide()[0]) if self.path is None else self.path.p
        eye = self.rig.locate(s.paid_out, tension, start)
        if self.path is None:
            self.path = Glide(eye, r.max_speed, r.max_accel, r.gain, r.ease_s, (self.rig.low, self.rig.high))
            ahead = floor(eye, s.pan, -max(s.tilt, 8.0), cfg.director.aim[2])
            c = cfg.director
            self.aim = Glide(c.wide()[1] if ahead is None else ahead, c.aim_speed, c.aim_accel, c.aim_gain, c.aim_ease_s)
            if c.style == "above":
                self.angles = Glide((s.pan, s.tilt, 0), c.turn_speed, c.turn_accel, c.turn_gain, c.aim_ease_s)
        self._poses.append((now, *eye, s.pan, s.tilt))
        if tension.max() > 1.25 * r.max_tension:
            return self._stop(now, "a cable pulls too hard")
        if tension.min() < 0.2 * r.min_tension:
            return self._stop(now, "a cable is slack")
        if np.linalg.norm(eye - self.path.p) > r.max_off_m:
            return self._stop(now, "the camera is not where it should be")
        if self.fault:
            return self._stop(now, self.fault)

        shot = self.shot = self._direct(now, eye)
        self.path.step(None if shot.eye is None else self.rig.clip(shot.eye), dt)
        self._look_at(shot, eye, dt)
        wanted = self.rig.tensions(self.path.p, self.path.a)
        # Where the winches would have the camera if the cables pulled as planned. Correcting the measured
        # place instead would chase the bounce of the cables, late, and make it grow.
        wound = self.rig.locate(s.paid_out, wanted, eye)
        velocity = self.path.v + r.hold_gain * (self.path.p - wound)
        lines = self.rig.line_speeds(eye, velocity, tension, wanted)
        pan, tilt = self._gimbal(eye, s, dt)
        return Command(now, lines, pan, tilt, shot.view, shot.why, eye)

    def _direct(self, now: float, eye: np.ndarray) -> Shot:
        b, way, at, trust = self.picker.ball, None, None, 0.0
        if b is not None:
            p = self._ball_point(self._track_eye, b, *b.at(now)[:2])
            way = direction(eye, p)[:2]
            # Where on the court: as if it were dribbled. Its size in the picture is too rough for this, and
            # a shot only comes out too far on the side of the rim.
            dribbled = floor(eye, *way, 0.9)
            court = self.cfg.court
            at = tuple(np.clip((p if dribbled is None else dribbled)[:2], 0.0, (court.length, court.width)))
            trust = min(max(1 - (now - b.seen - 0.3) / 0.6, 0.0), 1.0)
        return self.director.update(now, eye, way, at, trust, now - self._t_seen < self.cfg.director.blind_s)

    def _look_at(self, shot: Shot, eye: np.ndarray, dt: float) -> None:
        """
        Move the aim. From the side it is a point that glides over the court. Above the court such a point would
        pass under the camera and make it spin: there the pan and tilt glide.
        """
        if self.angles is None:
            self.aim.step(shot.aim, dt)
            return
        goal = shot.look
        if goal is None and shot.aim is not None:
            az, el, _ = direction(eye, shot.aim)
            goal = (az, -el)
        self.angles.step(None if goal is None else (*goal, 0.0), dt)

    def _gimbal(self, eye: np.ndarray, s: Sensors, dt: float) -> Tuple[float, float]:
        """Look at the aim, whatever the camera's flight and swing do."""
        g = self.cfg.gimbal
        az, el, _ = direction(eye, self.aim.p) if self.angles is None else (self.angles.p[0], -self.angles.p[1], 0)
        look = np.array([min(max(az, -g.max_pan), g.max_pan), min(max(-el, g.min_tilt), g.max_tilt)])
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
        eye = self.path.p if self.path is not None else np.full(3, math.nan)
        return Command(now, np.zeros(4), 0.0, 0.0, "", "fault: " + why, eye)

    def reset(self) -> None:
        """Somebody has looked at the rig and it is fine: go on from where the camera hangs."""
        with self._lock:
            self.fault = self.path = self._look = None
