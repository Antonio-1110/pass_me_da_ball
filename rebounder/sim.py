"""
sim.py

A pretend court to test the rebound stack on: shots that hit a rim and a
board, cameras with noise and delay, and a robot with limited acceleration.

The ball here is deliberately NOT the ball the tracker assumes. It spins, it
gets lift, it grips or slips on contact, and its bounce, drag and rolling
friction are drawn at random for every shot. The cameras are slightly
mis-calibrated too. Otherwise the tracker would only be tested against itself.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field, replace
from typing import List, Optional, Tuple

import numpy as np

from passer.physics import G, solve_speed

from .config import RIM, Config
from .fetch import Fetcher
from .geometry import Camera
from .odometry import Odometry
from .tracker import Detection

BOARD_X = 1.2
WALLS = (-2.0, 30.0), (-9.5, 9.5)
RING_R, ROD_R = 0.234, 0.009


class RealBall:
    """Spinning hollow ball: flight, rim, board, net, floor, rolling."""

    DT = 0.002

    def __init__(self, cfg: Config, p, v, w, rng: np.random.Generator):
        self.r, self.m = cfg.ball.diameter_m / 2, cfg.ball.mass_kg
        self.p, self.v, self.w = (np.array(a, float) for a in (p, v, w))
        self.k = 0.5 * 1.2 * math.pi * self.r ** 2 / self.m * rng.uniform(0.42, 0.58)
        self.lift = 0.5 * 1.2 * math.pi * self.r ** 3 / self.m * rng.uniform(0.5, 1.2)
        self.e_floor = rng.uniform(0.70, 0.80)
        self.e_rim = rng.uniform(0.50, 0.70)
        self.mu = rng.uniform(0.35, 0.7)
        self.roll = rng.uniform(0.10, 0.35)
        self.made = False
        self.rolling = False

    def _hit(self, n: np.ndarray, e: float) -> None:
        vn = float(self.v @ n)
        if vn >= 0:
            return
        vc = self.v + np.cross(self.w, -self.r * n)
        vt = vc - (vc @ n) * n
        s = float(np.linalg.norm(vt))
        jn = -(1 + e) * vn
        self.v = self.v + jn * n
        if s > 1e-6:                 # grip, or slip at the friction limit
            jt = -min(s / 2.5, self.mu * jn) * vt / s
            self.v = self.v + jt
            self.w = self.w + np.cross(-self.r * n, jt) / (2 / 3 * self.r ** 2)

    def step(self) -> None:
        dt = self.DT
        if self.rolling:
            s = np.linalg.norm(self.v)
            self.v *= max(s - (self.roll + self.k * s * s) * dt, 0.0) / max(s, 1e-9)
            self.p = self.p + self.v * dt
            return
        a = -self.k * np.linalg.norm(self.v) * self.v + self.lift * np.cross(self.w, self.v)
        a[2] -= G
        z0 = self.p[2]
        self.p = self.p + self.v * dt + 0.5 * a * dt * dt
        self.v = self.v + a * dt
        x, y, z = self.p
        if z > 2.5 and abs(x - RIM[0]) < 1.0 and abs(y) < 1.2:
            d = np.array([x - RIM[0], y])
            rho = float(np.linalg.norm(d))
            if rho > 1e-6:           # closest point on the ring
                n = self.p - np.array([RIM[0] + d[0] / rho * RING_R, d[1] / rho * RING_R,
                                       RIM[2] - ROD_R])
                gap = float(np.linalg.norm(n))
                if gap < self.r + ROD_R:
                    n /= gap
                    self.p = self.p + (self.r + ROD_R - gap) * n
                    self._hit(n, self.e_rim)
            if abs(x - BOARD_X) < self.r and abs(y) < 0.9 and 2.9 < z < 3.95:
                side = 1.0 if x > BOARD_X else -1.0
                self.p[0] = BOARD_X + side * self.r
                self._hit(np.array([side, 0, 0]), 0.70)
            if z0 >= 2.8 > z and rho < RING_R:    # through the net
                self.made = True
                self.v *= (0.3, 0.3, 0.5)
                self.w *= 0.3
        if self.p[2] < self.r and self.v[2] < 0:
            self.p[2] = self.r
            self._hit(np.array([0, 0, 1.0]), self.e_floor)
            if self.v[2] < 0.25:
                self.v[2], self.rolling = 0.0, True


def random_shot(cfg: Config, rng: np.random.Generator) -> Tuple[RealBall, np.ndarray]:
    """A shot from 4 to 7.2 m with backspin and human aiming errors, and the shooter's position."""
    d, side = rng.uniform(4.0, 7.2), math.radians(rng.uniform(-75, 75))
    foot = np.array([RIM[0] + d * math.cos(side), d * math.sin(side)])
    aim = np.array([RIM[0], 0.0]) - foot
    ang = math.radians(rng.normal(50, 2.5))
    speed, _ = solve_speed(d, RIM[2] - 2.1, math.degrees(ang), cfg.ball)
    speed *= rng.normal(1.0, 0.025)
    yaw = math.atan2(aim[1], aim[0]) + math.radians(rng.normal(0, 1.5))
    h = np.array([math.cos(yaw), math.sin(yaw), 0.0])
    v = speed * (math.cos(ang) * h + math.sin(ang) * np.array([0, 0, 1.0]))
    spin = 2 * math.pi * rng.uniform(1.0, 3.0)
    w = -spin * np.cross([0, 0, 1.0], h)      # backspin
    return RealBall(cfg, [*foot, 2.1], v, w, rng), foot


# ---------------------------------------------------------------------------
class SimCamera:
    """What the robot's camera reports, and what the tracker BELIEVES about it."""

    FPS = 30.0

    def __init__(self, cfg: Config, rng: np.random.Generator):
        self.rng, self.next = rng, rng.uniform(0, 1 / self.FPS)
        self.mount = Camera.on_robot(cfg.robot)
        self.rot_err = np.radians(rng.normal(0, 0.3, 3))
        self.pos_err = rng.normal(0, 0.02, 3)
        self.size_bias = rng.normal(1.0, 0.04)
        self.blind_until = 0.0
        self.min_r = cfg.detector.min_radius_px       # smaller than this is not reported

    def look(self, t: float, ball: RealBall, pose, vel, odo, tracker) -> Tuple[Camera, List[Detection]]:
        rng = self.rng
        shake = np.radians(rng.normal(0, 0.15, 3)) * min(1.0, abs(vel[0]) + abs(vel[1]))
        rx, ry, rz = self.rot_err + shake
        tilt = np.array([[1, -rz, ry], [rz, 1, -rx], [-ry, rx, 1]])
        true = self.mount.at(pose)
        true = replace(true, R=tilt @ true.R, pos=true.pos + self.pos_err)
        out = []
        if rng.random() < 0.25 / self.FPS:            # somebody walks past, ~every 4 s
            self.blind_until = t + rng.uniform(0.1, 0.4)
        if t > self.blind_until and rng.random() < 0.92 and true.sees(ball.p):
            u, v, r = true.project(ball.p, ball.r)[0]
            blur = 1 + 0.02 * np.linalg.norm(ball.v) + 0.3 * abs(vel[1])
            if r > self.min_r:
                out.append(Detection(u + rng.normal(0, 1.2 * blur), v + rng.normal(0, 1.2 * blur),
                                     max(2.0, r * self.size_bias + rng.normal(0, 0.8 * blur))))
        if rng.random() < 0.03:                       # something else that looks like a ball
            out.append(Detection(rng.uniform(0, 1536), rng.uniform(0, 864), rng.uniform(4, 40)))
        return self.mount.at(pose + odo), out


@dataclass
class Result:
    outcome: str = "missed"          # collected | player (has it, or it is next to them) | left | missed
    made: bool = False
    t_loose: float = 0.0             # when the ball came off the hoop (truth)
    t_done: float = float("nan")
    bumps: int = 0                   # ball hit the robot's body
    dist: float = 0.0                # metres driven
    errors: list = field(default_factory=list)      # (horizon s, metres)
    log: list = field(default_factory=list)


def run_shot(seed: int, predictive: bool = True, cfg: Optional[Config] = None, latency: float = 0.06,
             t_max: float = 90.0, walls: bool = False,
             keep_log: bool = False, camera=None) -> Result:
    """
    One shot from release until the robot has the ball. predictive=False is
    the Dec 10 design: stay parked until the ball has slowed below 1 m/s.
    walls=True plays in a hall with walls 2 m outside a FIBA court, and the
    robot told where they are. Otherwise the floor goes on for ever.
    camera: something with FPS, next and look() to use instead of SimCamera,
    e.g. one that renders and searches real images.
    """
    cfg = cfg or Config()
    if walls:
        cfg = replace(cfg, planner=replace(cfg.planner, x_range=WALLS[0], y_range=WALLS[1]))
    rc = cfg.robot
    ball, player = random_shot(cfg, np.random.default_rng([seed, 1]))
    rng = np.random.default_rng([seed, 2])
    cam, home = camera or SimCamera(cfg, rng), rc.home

    fetch = Fetcher(cfg, predictive)
    fetch.released(0.0)
    tr = fetch.tracker
    pose = np.array([*home, math.atan2(RIM[1] - home[1], RIM[0] + 0.5 - home[0])])
    # Where it THINKS it is: parked slightly wrong, wheels a bit bigger or smaller
    # than believed, a gyro that is not quite to scale and creeps.
    odom = Odometry(pose + np.array([*rng.normal(0, 0.02, 2), math.radians(rng.normal(0, 0.7))]))
    wheel, scale = rng.normal(1.0, 0.01), rng.normal(1.0, 0.005)
    creep = math.radians(rng.normal(0, 0.1))
    travelled = turned = 0.0
    vel = np.zeros(2)
    cmd = (0.0, 0.0)
    inbox: deque = deque()
    res = Result()
    forecasts: list = []
    next_ctl = next_plan = 0.0
    t, dt, bump_at = 0.0, RealBall.DT, -1.0

    while t < t_max:
        v0 = ball.v.copy()
        ball.step()
        t += dt
        # Loose from the first contact with rim or board, or the floor for an air ball.
        if not res.t_loose and np.linalg.norm(ball.v - v0) > 0.3:
            res.t_loose = t

        if t >= cam.next or t >= next_ctl:
            odom.update(t, travelled * wheel, turned * scale + creep * t)
            odo = np.array(odom.pose) - pose
        if t >= cam.next:
            cam.next += 1 / cam.FPS
            inbox.append((t, *cam.look(t, ball, pose, vel, odo, tr)))
        while inbox and t >= inbox[0][0] + latency:
            fetch.see(*inbox.popleft())

        if t >= next_plan:
            next_plan += 0.1
            fetch.think(t, odom.pose, vel[0], tuple(player))
            if fetch.path is not None:
                for hz in (0.5, 1.0):
                    forecasts.append((t + hz, hz, fetch.path[int(round(hz / cfg.planner.dt)), :2]))
        while forecasts and t >= forecasts[0][0]:
            f = forecasts.pop(0)
            if bump_at < 0:
                res.errors.append((f[1], float(np.linalg.norm(f[2] - ball.p[:2]))))
        forecasts.sort(key=lambda f: f[0])

        if t >= next_ctl:
            next_ctl += 0.02
            cmd = fetch.command(t, odom.pose)
            if keep_log:
                res.log.append((t, *ball.p, *pose, *(tr.x[:3] if tr.x is not None else [np.nan] * 3),
                                *(fetch.plan.ball if fetch.plan else (np.nan, np.nan))))

        # robot: first-order limits on acceleration, no wheel slip
        lim = np.array([rc.a_max, rc.alpha_max]) * dt
        vel += np.clip(np.array(cmd) - vel, -lim, lim)
        pose += np.array([vel[0] * math.cos(pose[2]), vel[0] * math.sin(pose[2]), vel[1]]) * dt
        travelled += vel[0] * dt
        turned += vel[1] * dt
        res.dist += abs(vel[0]) * dt

        # ball meets robot
        c, s = math.cos(pose[2]), math.sin(pose[2])
        d = ball.p[:2] - pose[:2]
        fx, fy = c * d[0] + s * d[1], -s * d[0] + c * d[1]
        if ball.p[2] < rc.max_ball_z + 0.02 and rc.pocket_m < fx < rc.mouth_m and abs(fy) < 0.12:
            closing = vel[0] - (c * ball.v[0] + s * ball.v[1])
            if closing < 2 * rc.max_closing_mps:      # the roller has it
                res.outcome, res.t_done = "collected", t
                break
        if ball.p[2] < 0.35 + ball.r and -0.33 - ball.r < fx < 0.33 + ball.r and abs(fy) < 0.24 + ball.r:
            n = d / max(np.linalg.norm(d), 1e-6)
            vr = vel[0] * np.array([c, s])
            into = float((ball.v[:2] - vr) @ n)
            if into < 0:
                ball.v[:2] -= 1.5 * into * n
                if t - bump_at > 0.3:
                    res.bumps += 1
                bump_at = t

        # At the player's feet, or at rest where the robot must leave it to them.
        gap = np.linalg.norm(ball.p[:2] - player)
        if ball.p[2] < 0.3 and (gap < 0.4 or gap < cfg.planner.player_keepout_m
                                and np.linalg.norm(ball.v) < 0.05):
            res.outcome, res.t_done = "player", t
            break
        pc = cfg.planner
        if walls:
            for i, (lo, hi) in enumerate(WALLS):
                if (ball.p[i] < lo + ball.r and ball.v[i] < 0) or (ball.p[i] > hi - ball.r and ball.v[i] > 0):
                    ball.v[i] *= -0.5
        elif not (pc.x_range[0] < ball.p[0] < pc.x_range[1] and
                pc.y_range[0] < ball.p[1] < pc.y_range[1]):
            res.outcome, res.t_done = "left", t
            break
    res.made = ball.made
    return res
