"""
dynamics.py

How a loose ball moves: flight with drag, floor bounces, then rolling. The
same step function runs the tracker (on many hypotheses at once) and the
prediction of where the ball is going.

State rows are [x, y, z, vx, vy, vz], z being the height of the ball CENTRE.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np

from passer.physics import G, drag_k

from .config import Config


class BallDynamics:
    def __init__(self, cfg: Config):
        self.c = cfg.dynamics
        self.r = cfg.ball.diameter_m / 2
        self.k = drag_k(cfg.ball)

    def rolling(self, S: np.ndarray) -> np.ndarray:
        return (S[:, 2] <= self.r + 1e-3) & (np.abs(S[:, 5]) < self.c.settle_mps)

    def step(self, S: np.ndarray, dt: float, bounced: bool) -> Tuple[np.ndarray, np.ndarray]:
        """
        Advance (N, 6) states by dt (keep it under ~50 ms: one bounce per step).
        `bounced`: has the ball already touched the floor? Returns the new
        states and a mask of the rows that bounced.
        """
        S = S.copy()
        S[:, 2] = np.maximum(S[:, 2], self.r)
        p, v = S[:, :3], S[:, 3:]
        roll = self.rolling(S)

        a = -self.k * np.linalg.norm(v, axis=1)[:, None] * v
        a[:, 2] -= G
        out = np.hstack([p + v * dt + 0.5 * a * dt * dt, v + a * dt])

        hit = ~roll & (out[:, 2] < self.r) & (out[:, 5] < 0)
        if hit.any():
            ph, vh, ah = p[hit], v[hit], a[hit]
            g = -ah[:, 2]
            drop = np.maximum(ph[:, 2] - self.r, 0.0)
            tau = np.clip((vh[:, 2] + np.sqrt(vh[:, 2] ** 2 + 2 * g * drop)) / g, 0, dt)[:, None]
            ph = ph + vh * tau + 0.5 * ah * tau ** 2
            vh = vh + ah * tau
            vh[:, :2] *= 1.0 if bounced else self.c.first_bounce_keep
            up = -self.c.restitution * vh[:, 2]
            settle = up < self.c.settle_mps
            vh[:, 2] = np.where(settle, 0.0, up)
            rest = (dt - tau)
            ph = ph + vh * rest
            fall = np.where(settle, 0.0, G)[:, None] * rest
            ph[:, 2:] -= 0.5 * fall * rest
            vh[:, 2:] -= fall
            out[hit] = np.hstack([ph, vh])

        if roll.any():
            vr = v[roll].copy()
            vr[:, 2] = 0.0
            speed = np.linalg.norm(vr, axis=1)
            new = np.maximum(speed - (self.c.roll_decel_mps2 + self.k * speed ** 2) * dt, 0.0)
            v2 = vr * (new / np.maximum(speed, 1e-9))[:, None]
            out[roll] = np.hstack([p[roll] + 0.5 * (vr + v2) * dt, v2])

        out[:, 2] = np.maximum(out[:, 2], self.r)
        return out, hit

    def path(self, state: np.ndarray, bounced: bool, horizon: float,
             dt: float) -> np.ndarray:
        """(M, 6) predicted states at 0, dt, 2 dt, ... from one state."""
        S = np.asarray(state, float)[None]
        out = [S[0]]
        for _ in range(int(round(horizon / dt))):
            S, hit = self.step(S, dt, bounced)
            bounced = bounced or bool(hit[0])
            out.append(S[0])
        return np.array(out)
