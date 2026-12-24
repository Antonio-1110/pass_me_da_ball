"""
tracker.py

3-D ball position and velocity from ball detections in one or more cameras.

A cubature Kalman filter (12 hypotheses, no Jacobians) works directly on
pixels, so any number of cameras can feed it, at any time, with no stereo
matching. One camera is enough in flight: the ball's size gives a rough
range, and gravity, whose value we know, sharpens it over a few frames.

A ball that hits the rim, the board or a player leaves its predicted path.
Several detections in a row outside the gate are taken as such a deflection:
the position is kept and the velocity is learned again.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import numpy as np

from .config import RIM, Config
from .dynamics import BallDynamics
from .geometry import Camera


@dataclass
class Detection:
    u: float                         # ball centre, undistorted pixels
    v: float
    r: float                         # apparent radius (px)


class BallTracker:
    MAX_STEP = 0.03

    def __init__(self, cfg: Config):
        self.cfg, self.c = cfg, cfg.tracker
        self.dyn = BallDynamics(cfg)
        self._still: List[tuple] = []     # (time, direction) of round things that hang in the air
        self.reset()

    def reset(self) -> None:
        self.x: Optional[np.ndarray] = None
        self.P: Optional[np.ndarray] = None
        self.t = 0.0                 # time the state refers to
        self.t_seen = 0.0            # last accepted detection
        self.n = 0                   # detections since the start or last deflection
        self.bounced = False         # touched the floor yet?
        self.loose = False           # has come off the hoop, or is on the floor
        self._rejected = 0
        self._top = 0.0
        self._heights: List[tuple] = []   # (time, z) over the last still_s

    @property
    def ready(self) -> bool:
        return self.x is not None and self.n >= self.c.min_updates and not self._hangs

    def expect(self, t: float, cam: Camera):
        """(u, v, r) where the ball should appear at time t, or None. Changes nothing."""
        if not self.ready:
            return None
        S = self.x[None]
        for _ in range(int(np.ceil(max(t - self.t, 0.0) / self.MAX_STEP))):
            S, _ = self.dyn.step(S, self.MAX_STEP, self.bounced)
        return tuple(cam.project(S[:, :3], self.dyn.r)[0]) if cam.sees(S[0, :3]) else None

    # -- filter ------------------------------------------------------------
    def _points(self) -> np.ndarray:
        P = 0.5 * (self.P + self.P.T) + 1e-9 * np.eye(6)
        L = np.linalg.cholesky(P) * np.sqrt(6)
        return np.vstack([self.x + L.T, self.x - L.T])

    def _predict(self, dt: float) -> None:
        S, hits = self.dyn.step(self._points(), dt, self.bounced)
        rolling = self.dyn.rolling(self.x[None])[0]
        self.x = S.mean(axis=0)
        d = S - self.x
        q = (self.c.roll_accel_noise if rolling else self.c.accel_noise) ** 2
        I = np.eye(3)
        Q = q * np.block([[dt ** 4 / 4 * I, dt ** 3 / 2 * I], [dt ** 3 / 2 * I, dt * dt * I]])
        if hits.mean() >= 0.5:       # a bounce: unknown spin and floor
            f = 0.05 if self.bounced else 0.25
            sd = np.array([f, f, 0.05]) * np.linalg.norm(self.x[3:]) + 0.05
            Q[3:, 3:] += np.diag(sd ** 2)
            self.bounced = True
        self.P = d.T @ d / len(S) + Q

    def advance(self, t: float) -> None:
        while self.x is not None and t - self.t > 1e-6:
            dt = min(self.MAX_STEP, t - self.t)
            self._predict(dt)
            self.t += dt

    def _innovation(self, cam: Camera, det: Detection):
        S = self._points()
        Z = cam.project(S[:, :3], self.dyn.r)
        z = Z.mean(axis=0)
        dz, dx = Z - z, S - self.x
        # Allow for motion blur, and for bounding circles that are a bit off.
        sr = 1.0 + self.c.radius_noise_frac * det.r
        R = np.diag([self.c.pixel_noise ** 2] * 2 + [sr ** 2])
        Pz = dz.T @ dz / len(S) + R
        inn = np.array([det.u, det.v, det.r]) - z
        Pi = np.linalg.inv(Pz)
        return inn, Pz, dx.T @ dz / len(S) @ Pi, float(inn @ Pi @ inn)

    # -- public ------------------------------------------------------------
    def update(self, t: float, cam: Camera, detections: List[Detection]) -> None:
        """Feed one frame, stamped with its CAPTURE time. Older frames than the state are dropped."""
        if self.x is not None and t < self.t - 1e-3:
            return
        self.advance(t)
        if self.x is not None:
            hidden = not cam.sees(self.x[:3])
            lost = (self.c.lost_hidden_s if hidden else self.c.lost_after_s) if self.ready else 0.15
            if t - self.t_seen > lost:
                self.reset()
        if not detections:
            return
        if self.x is None:
            self._still = [q for q in self._still if t - q[0] < 3.0]
            new = [d for d in detections if all(self._ray(cam, d) @ way < 0.999 for _, way in self._still)]
            if new:
                self._start(t, cam, max(new, key=lambda d: d.r))
            return

        best = min(((*self._innovation(cam, d), d) for d in detections), key=lambda m: m[3])
        if best[3] > self.c.gate:
            self._rejected += 1
            if self._rejected < self.c.hits_for_deflection:
                return
            before = (self.x.copy(), self.P.copy(), self.n, self.loose)
            self._deflected(cam, best[4])
            best = (*self._innovation(cam, best[4]), best[4])
            if best[3] > self.c.gate:     # not a deflection: this is another object
                if before[2] >= self.c.min_updates and before[0][2] < 0.4:
                    # A ball on the floor doesn't jump away. Stay with it until it counts as lost.
                    self.x, self.P, self.n, self.loose = before
                    self._rejected = 0
                    return
                self.reset()
                self._start(t, cam, best[4])
                return
        inn, Pz, K = best[:3]
        self.x = self.x + K @ inn
        self.P = self.P - K @ Pz @ K.T
        self.x[2] = max(self.x[2], self.dyn.r)
        self.n += 1
        self._rejected = 0
        self.t_seen = t
        self._heights = [h for h in self._heights if t - h[0] < self.c.still_s] + [(t, self.x[2])]
        if self._hangs and t - self._heights[0][0] > 0.8 * self.c.still_s:
            self._still.append((t, self._ray(cam, best[4])))     # look at other things for a while
            self.reset()
            return
        self._note_phase()

    @property
    def _hangs(self) -> bool:
        """
        Up in the air and not falling: a lamp, a head, a ball in somebody's hands.
        In 0.5 s gravity moves a free ball at least 0.3 m, even over the top.
        """
        z = [h for _, h in self._heights]
        return bool(z) and min(z) > 0.45 and max(z) - min(z) < 0.2

    def _ray(self, cam: Camera, det: Detection) -> np.ndarray:
        d = cam.locate(det.u, det.v, det.r, self.dyn.r) - cam.pos
        return d / np.linalg.norm(d)

    def _start(self, t: float, cam: Camera, det: Detection) -> None:
        p = cam.locate(det.u, det.v, det.r, self.dyn.r)
        ray = self._ray(cam, det)
        rng = np.linalg.norm(p - cam.pos)
        along = (1.0 / det.r + self.c.radius_noise_frac) * rng
        Pp = along ** 2 * np.outer(ray, ray) + 0.03 ** 2 * np.eye(3)
        self.x = np.concatenate([p, np.zeros(3)])
        self.x[2] = max(self.x[2], self.dyn.r)
        self.P = np.zeros((6, 6))
        self.P[:3, :3], self.P[3:, 3:] = Pp, 5.0 ** 2 * np.eye(3)
        self.t = self.t_seen = t
        self.n = 1
        self._heights = [(t, self.x[2])]

    def _deflected(self, cam: Camera, det: Detection) -> None:
        self.P[:3, 3:] = self.P[3:, :3] = 0.0
        self.P[:3, :3] += 0.15 ** 2 * np.eye(3)
        self.P[3:, 3:] = self.c.deflection_speed ** 2 * np.eye(3)
        self.x[3:] *= 0.3
        self.n = 0
        self._rejected = 0
        near_hoop = np.linalg.norm(self.x[:3] - RIM) < 1.2
        self.loose = self.loose or bool(near_hoop)

    def _note_phase(self) -> None:
        """A shot on its way to the hoop is not a rebound; everything after it is."""
        if not self.ready:
            return
        z, vz = self.x[2], self.x[5]
        self._top = max(self._top, z)
        falling = self._top > 2.4 and vz < 0 and z < RIM[2] - 0.2
        if falling or z < 0.4:
            self.loose = True
