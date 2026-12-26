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
from .deliver import Rounds
from .fetch import Fetcher
from .geometry import Camera
from .locate import Locator
from .odometry import Odometry
from .tracker import Detection
from .wide import WideCamera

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
        self.entering = False        # came to the thrower's opening from the front

    def kick(self, v) -> None:
        """Off along the floor."""
        self.v, self.w = np.array([*v, 0.0]), np.zeros(3)
        self.p[2], self.rolling = self.r, True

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
    """
    A shot from 4 to 7.2 m with backspin and human aiming errors, and the shooter's position.
    Nobody shoots from the thrower or from the 3 x 2 m in front of its opening.
    """
    while True:
        d, side = rng.uniform(4.0, 7.2), math.radians(rng.uniform(-75, 75))
        foot = np.array([RIM[0] + d * math.cos(side), d * math.sin(side)])
        if not cfg.dock.at:
            break
        x, y, deg = cfg.dock.at
        h = np.array([math.cos(math.radians(deg)), math.sin(math.radians(deg))])
        if not -3.0 < (foot - [x, y]) @ h < 2.0 or abs((foot - [x, y]) @ [-h[1], h[0]]) > 1.0:
            break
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
STAND = [(-1.95, -0.3, -1.95, 0.3, 0.45), (-2.5, -0.3, -2.5, 0.3, 0.45)]
BENCHES = [(5.0, y, 8.0, y, 0.25) for y in (-8.6, 8.6)]


class Clutter:
    """The hoop's stand, two benches, the shooter, and two people who wander about and do not look."""

    WALKERS = 2

    def __init__(self, player: np.ndarray, home, rng: np.random.Generator, dock=None):
        self.dock = dock
        things = STAND + BENCHES + [tuple(f) for f in (dock.fixed() if dock else [])]
        # as rows of circles
        self.rng, self.fixed = rng, np.array(
            [(x0 + k * (x1 - x0), y0 + k * (y1 - y0), r) for x0, y0, x1, y1, r in things
             for k in np.linspace(0, 1, 11)])
        self.people = np.array([player, *rng.uniform((1, -7), (12, 7), (self.WALKERS, 2))])
        self.goals, self.pace = self.people.copy(), np.array([0.0, *rng.uniform(0.7, 1.5, self.WALKERS)])
        self.touching, self.hits, self.touches = np.zeros(len(self.fixed) + len(self.people), bool), 0, 0

    def step(self, ball: RealBall, pose, v: float, dt: float) -> None:
        for i in range(1, len(self.people)):
            d = self.goals[i] - self.people[i]
            far = float(np.linalg.norm(d))
            if far > 0.1:
                self.people[i] += d / far * self.pace[i] * dt
            elif self.rng.random() < dt / 2:        # stand about for ~2 s, then go elsewhere
                self.goals[i] = self.rng.uniform((1, -7), (12, 7))
        xyr = np.vstack([self.fixed, np.column_stack([self.people, np.full(len(self.people), 0.3)])])
        # ball
        tall = np.array([0.55] * 11 * len(STAND) + [0.5] * 11 * len(BENCHES)
                        + [1.0] * (len(self.fixed) - 11 * len(STAND + BENCHES)) + [1.7] * len(self.people))
        d = ball.p[:2] - xyr[:, :2]
        gap = np.linalg.norm(d, axis=1)
        for i in np.flatnonzero((gap < xyr[:, 2] + ball.r) & (ball.p[2] < tall)):
            if i == len(self.fixed):                # the shooter just takes it
                continue
            if self.dock and i < len(self.fixed) and _in_opening(ball, self.dock):
                continue
            n = d[i] / max(gap[i], 1e-6)
            into = float(ball.v[:2] @ n)
            if into < 0:
                ball.v[:2] -= 1.5 * into * n
        # Robot, a 0.8 x 0.5 m box. People walk into it, too; that does not count,
        # only the robot closing in on them at more than 0.3 m/s.
        c, s = math.cos(pose[2]), math.sin(pose[2])
        rel = xyr[:, :2] - pose[:2]
        fx, fy = rel @ [c, s], rel @ [-s, c]
        out = np.hypot(fx - np.clip(fx, -0.33, 0.47), fy - np.clip(fy, -0.25, 0.25))
        touch = out < xyr[:, 2]
        towards = v * fx / np.maximum(np.hypot(fx, fy), 1e-6)
        new = touch & ~self.touching & (towards > 0.05)
        self.hits += int(new[:len(self.fixed)].sum())
        self.touches += int((new & (towards > 0.3))[len(self.fixed):].sum())
        self.touching = touch


class SimCamera:
    """What the robot's camera reports, and what the tracker BELIEVES about it."""

    FPS = 30.0
    MIN_TAG_PX = 25.0                # smaller tags are not found

    def __init__(self, cfg: Config, rng: np.random.Generator):
        self.rng, self.next = rng, rng.uniform(0, 1 / self.FPS)
        self.mount = Camera.on_robot(cfg.robot)
        self.sides = WideCamera(cfg.wide).sides if cfg.wide.use else []
        self.rot_err = np.radians(rng.normal(0, 0.3, 3))
        self.pos_err = rng.normal(0, 0.02, 3)
        self.size_bias = rng.normal(1.0, 0.04)
        self.blind_until = 0.0
        self.min_r = cfg.detector.min_radius_px       # smaller than this is not reported

    def _true(self, pose, vel) -> Camera:
        shake = np.radians(self.rng.normal(0, 0.15, 3)) * min(1.0, abs(vel[0]) + abs(vel[1]))
        rx, ry, rz = self.rot_err + shake
        tilt = np.array([[1, -rz, ry], [rz, 1, -rx], [-ry, rx, 1]])
        true = self.mount.at(pose)
        return replace(true, R=tilt @ true.R, pos=true.pos + self.pos_err)

    def tags(self, corners: dict, pose, vel, people=()) -> list:
        """[(id, pixels)] of the tags that are big enough in the picture and not behind somebody."""
        cam, out = self._true(pose, vel), []
        for k, P in corners.items():
            P = np.asarray(P)
            mid, across = P.mean(0), P[1] - P[0]
            d = mid - cam.pos
            if (d[0] * across[1] - d[1] * across[0]) > 0 or not all(cam.sees(p) for p in P):
                continue                             # from behind, or not all of it in the picture
            u = [np.clip((p - cam.pos[:2]) @ d[:2] / (d[:2] @ d[:2]), 0, 1) for p in people]
            if any(np.linalg.norm(cam.pos[:2] + s * d[:2] - p) < 0.3 for s, p in zip(u, people)):
                continue
            px = cam.project(P, 0.0)[:, :2]
            sides = np.linalg.norm(px - np.roll(px, 1, axis=0), axis=1)
            if sides.min() > self.MIN_TAG_PX and self.rng.random() < 0.9:
                out.append((k, px + self.rng.normal(0, 0.4, px.shape)))
        return out

    def look(self, t: float, ball: RealBall, pose, vel, odo, tracker) -> Tuple[Camera, List[Detection]]:
        rng = self.rng
        true, out = self._true(pose, vel), []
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

    def boxes(self, pose, people: np.ndarray) -> list:
        """Boxes a person detector would draw. It misses more, the further away they are."""
        return self._boxes(self.mount.at(pose), people, (3, 10), (0.1, 0.7))

    def wide_boxes(self, pose, people: np.ndarray) -> list:
        """(camera on the robot, boxes) for the fisheye. Missed and false ones as on 300 rendered pictures."""
        out = [(c, self._boxes(c.at(pose), people, (0.8, 1.5, 4, 6.5, 12), (0.2, 0.07, 0.07, 0.18, 0.7))) for c in self.sides]
        if self.rng.random() < 0.09:
            c, boxes = out[self.rng.integers(2)]
            u, far = self.rng.uniform(0, c.size[0]), self.rng.uniform(1, 9)
            y = c.cy + c.f * c.pos[2] / far
            boxes.append((u - 0.25 * c.f / far, y - 1.7 * c.f / far, u + 0.25 * c.f / far, y))
        return out

    def _boxes(self, cam: Camera, people: np.ndarray, at, miss) -> list:
        out = []
        w, h = cam.size
        for p in people:
            far = np.linalg.norm(p - cam.pos[:2])
            if not cam.sees([*p, 0.62]) or self.rng.random() < np.interp(far, at, miss):
                continue
            (u, foot, half), (_, head, _) = cam.project(np.array([[*p, 0.0], [*p, 1.7]]), 0.25)
            n = self.rng.normal(0, 2 + 0.02 * (foot - head), 4)
            out.append((max(0, u - half + n[0]), max(0, head + n[1]),
                        min(w, u + half + n[2]), min(h, foot + n[3])))
        return out


@dataclass
class Result:
    outcome: str = "missed"          # collected | player (has it, or it is next to them) | left | missed
                                     # rounds: returned | rolled in (by itself) | missed
    made: bool = False
    t_loose: float = 0.0             # when the ball came off the hoop (truth)
    t_done: float = float("nan")
    bumps: int = 0                   # ball hit the robot's body
    dist: float = 0.0                # metres driven
    hits: int = 0                    # drove into the stand or a bench
    touches: int = 0                 # drove into a person
    t_back: float = float("nan")     # the thrower has the ball
    t_home: float = float("nan")     # and the robot is back in place
    kicks: int = 0                   # times the shooter kicked the ball away
    drops: int = 0                   # times it let go of a ball
    errors: list = field(default_factory=list)      # (horizon s, metres)
    log: list = field(default_factory=list)


def _in_opening(ball: RealBall, dock):
    """(how far in, how far left of the middle, way in, left) if the ball is in the dock's flared opening."""
    if not dock.at or ball.p[2] > 0.3:
        ball.entering = False
        return None
    x, y, deg = dock.at
    h = np.array([math.cos(math.radians(deg)), math.sin(math.radians(deg))])
    n = np.array([-h[1], h[0]])
    d = ball.p[:2] - [x, y]
    a, left = float(d @ h), float(d @ n)
    inside = -ball.r < a < 0.5 and abs(left) < dock.opening_m
    ball.entering = inside and (ball.entering or a < 0.05)       # not from above or through the side
    return (a, left, h, n) if ball.entering else None


def _into_dock(ball: RealBall, dock) -> bool:
    """The flares guide a ball that comes in off the middle. True once the rollers have it."""
    where = _in_opening(ball, dock)
    if not where:
        return False
    a, left, h, n = where
    if a > dock.funnel_m - 0.05:
        return float(ball.v[:2] @ h) > 0.1
    room = dock.opening_m + (dock.throat_m - dock.opening_m) * max(a, 0) / dock.funnel_m - ball.r
    out = math.copysign(1.0, left)
    if abs(left) > room and float(ball.v[:2] @ n) * out > -0.2:
        ball.v[:2] = 0.7 * float(ball.v[:2] @ h) * h - 0.3 * out * n
    return False


def run_shot(seed: int, predictive: bool = True, cfg: Optional[Config] = None, latency: float = 0.06,
             t_max: float = 90.0, walls: bool = False,
             clutter: bool = False, avoid: bool = True,
             keep_log: bool = False, camera=None, rounds: bool = False) -> Result:
    """
    One shot from release until the robot has the ball. predictive=False is
    the Dec 10 design: stay parked until the ball has slowed below 1 m/s.
    walls=True plays in a hall with walls 2 m outside a FIBA court, and the
    robot told where they are. Otherwise the floor goes on for ever.
    clutter=True adds the hoop's stand, two benches and three people.
    avoid=False switches the robot's obstacle avoidance off, for comparison.
    camera: something with FPS, next and look() to use instead of SimCamera,
    e.g. one that renders and searches real images. If it also has
    fix(t, pose, vel, odometry), that may correct the odometry first.
    rounds=True goes on after the pickup until the ball is in the thrower and
    the robot back in place ("returned"). It needs cfg.dock.at. The position is
    then corrected with the tags on the thrower, not with court lines. The
    shooter kicks away a ball that comes to their feet, and a ball that rolls
    into the thrower by itself ends the round.
    """
    cfg = cfg or Config()
    if walls:
        (x0, x1), (y0, y1) = WALLS
        cfg = replace(cfg, nav=replace(cfg.nav, boundary=((x0, y0), (x1, y0), (x1, y1), (x0, y1))))
    cfg = replace(cfg, nav=replace(cfg.nav, fixed=tuple(STAND + BENCHES) if clutter and avoid else ()))
    rc = cfg.robot
    ball, player = random_shot(cfg, np.random.default_rng([seed, 1]))
    rng = np.random.default_rng([seed, 2])
    cam, home = camera or SimCamera(cfg, rng), rc.home

    things = Clutter(player, home, np.random.default_rng([seed, 3]), cfg.dock) if clutter else None
    fetch = (Rounds if rounds else Fetcher)(cfg, predictive)
    dock, held, roller = cfg.dock, False, 1
    loc = Locator(cfg) if rounds else None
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
    faces: deque = deque()
    res = Result()
    forecasts: list = []
    next_ctl = next_plan = next_people = next_kick = 0.0
    next_wide = 0.1
    kicks = np.random.default_rng([seed, 4])
    t, dt, bump_at, frames = 0.0, RealBall.DT, -1.0, 0

    while t < t_max:
        v0 = ball.v.copy()
        if not held and math.isnan(res.t_back):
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
            frames += 1
            if loc and loc.tags and frames % cfg.court.every == 0:
                before = odom.pose
                if loc.see_tags(t, cam.tags(loc.tags, pose, vel, things.people if things else ()), cam.mount, odom):
                    fetch.moved(before, odom.pose)
                    odo = np.array(odom.pose) - pose
            if hasattr(cam, "fix"):
                before = odom.pose
                if cam.fix(t, pose, vel, odom):
                    fetch.moved(before, odom.pose)
                    odo = np.array(odom.pose) - pose
            inbox.append((t, *cam.look(t, ball, pose, vel, odo, tr)))
        while inbox and t >= inbox[0][0] + latency:
            fetch.see(*inbox.popleft())

        if things and avoid and t >= next_people:     # latency: seen now, used in 60 ms
            next_people += 0.2
            faces.append((t, cam.mount.at(pose + odo), cam.boxes(pose, things.people)))
        if things and avoid and cfg.wide.use and t >= next_wide:         # in turn with the front camera
            next_wide += 0.2
            faces += [(t, c.at(pose + odo), b) for c, b in cam.wide_boxes(pose, things.people)]
        while faces and t >= faces[0][0] + latency:
            fetch.nav.see(*faces.popleft())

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
            if rounds:
                *cmd, roller = fetch.run(t, odom.pose, held)
            else:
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

        if things:
            things.step(ball, pose, vel[0], dt)
            res.hits, res.touches = things.hits, things.touches

        c, s = math.cos(pose[2]), math.sin(pose[2])
        if rounds:
            if res.t_back <= t:
                if fetch.state == "wait":
                    res.outcome, res.t_home = "returned", t
                    break
                continue
            if held:
                ball.p = np.array([pose[0] + rc.pocket_m * c, pose[1] + rc.pocket_m * s, ball.r])
                ball.v[:] = 0
                if roller > 0:
                    continue
                held, res.drops, ball.rolling = False, res.drops + 1, True
                out = (vel[0] + dock.eject_mps * rng.uniform(0.7, 1.3)) * np.array([c, s])
                ball.v = np.array([*(out + rng.normal(0, 0.05) * np.array([-s, c])), 0.0])
            if _into_dock(ball, dock):
                res.t_back = t
                if not res.drops:
                    res.outcome = "rolled in"
                    break
                ball.p[:] = (0, 0, -50)
                continue

        # ball meets robot
        d = ball.p[:2] - pose[:2]
        fx, fy = c * d[0] + s * d[1], -s * d[0] + c * d[1]
        if ball.p[2] < rc.max_ball_z + 0.02 and rc.pocket_m < fx < rc.mouth_m and abs(fy) < 0.12:
            closing = vel[0] - (c * ball.v[0] + s * ball.v[1])
            if roller > 0 and closing < 2 * rc.max_closing_mps:      # the roller has it
                if rounds:
                    held = True
                    if math.isnan(res.t_done):
                        res.t_done = t
                    continue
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
            if not rounds:
                res.outcome, res.t_done = "player", t
                break
            if t > next_kick:
                next_kick, res.kicks = t + 1.0, res.kicks + 1
                way = math.atan2(*(ball.p[:2] - player)[::-1]) + kicks.normal(0, math.radians(40))
                ball.kick(kicks.uniform(1.5, 3.5) * np.array([math.cos(way), math.sin(way)]))
        if walls:
            for i, (lo, hi) in enumerate(WALLS):
                if (ball.p[i] < lo + ball.r and ball.v[i] < 0) or (ball.p[i] > hi - ball.r and ball.v[i] > 0):
                    ball.v[i] *= -0.5
        elif not fetch.nav.area.inside(ball.p[:2])[0]:
            res.outcome, res.t_done = "left", t
            break
    res.made = ball.made
    return res
