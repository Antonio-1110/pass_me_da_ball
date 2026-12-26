"""
sim.py

Tries the overhead camera on the made-up games of streamcam/sim.py.

    python -m overcam.sim [--games 40] [--seconds 120]

The rig is simulated with forces: a weight on four springy cables, winches that
follow their speed with a lag, encoders whose zero is a few mm off, load cells
and a gimbal with small errors. The networks are replaced by how often they
find a ball or a person of that size.
"""

from __future__ import annotations

import argparse
import math
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np

from rebounder.tracker import Detection
from streamcam.sim import FOUND, RIMS, WIDTH, Game
from streamcam.sim import World as Side

from .camera import OverheadCamera, Sensors
from .config import Config, load_config
from .director import Order
from .rig import G, Rig
from .view import Pose, View, direction

HZ = 50                                  # control steps per second


@dataclass
class Setup:
    press: bool = False                  # games where the defence holds play up at half court
    fps: float = 10.0                    # pictures that get looked at
    latency_s: float = 0.12              # from the picture to its result
    false_per_frame: float = 0.10
    find_scale: float = 1.0
    spare_balls: int = 2
    spectators: int = 14
    exposure_s: float = 1 / 250
    winch_lag_s: float = 0.04
    winch_gain: float = 1.0              # the winches really turn this much for 1 asked
    zero_error_m: float = 0.004          # encoder zero of each cable
    tension_noise_n: float = 2.0
    gimbal_lag_s: float = 0.04
    gimbal_error_deg: float = 0.15       # slowly changing
    damping: float = 0.3                 # of a cable's stretching, kN per m/s


class Plant:
    """The camera on its cables."""

    def __init__(self, cfg: Config, s: Setup, rng: np.random.Generator):
        self.rig, self.s, self.r = Rig(cfg.rig), s, rng
        self.p = np.array(cfg.director.half_court[:3], float)
        self.v = np.zeros(3)
        self.tension = self.rig.tensions(self.p)
        self.out = self.rig.paid_out(self.p, self.tension)
        self.rate = np.zeros(4)
        self.zero = rng.normal(0, s.zero_error_m, 4)
        self.pan, self.tilt = 0.0, 30.0
        self.turn = np.zeros(2)
        self.wobble = np.zeros(2)

    def step(self, lines, pan_dps: float, tilt_dps: float, dt: float) -> None:
        n = max(int(math.ceil(dt / 0.001)), 1)
        h, s, c = dt / n, self.s, self.rig.c
        m, a, k = c.mass_kg, self.rig.a, c.stiffness_n
        lines = np.asarray(lines) * s.winch_gain
        for _ in range(n):
            self.rate += (lines - self.rate) * (h / s.winch_lag_s)
            self.out = self.out + self.rate * h
            d = a - self.p
            L = np.sqrt((d * d).sum(1))
            u = d / L[:, None]
            stretching = -(u @ self.v) - self.rate
            self.tension = np.maximum(k * (L - self.out) / self.out + 1000 * s.damping * stretching, 0.0) * (L > self.out)
            self.v = self.v + h * (self.tension @ u / m - (0, 0, G))
            self.p = self.p + h * self.v
        self.turn += (np.array([pan_dps, tilt_dps]) - self.turn) * min(1.0, dt / s.gimbal_lag_s)
        self.pan, self.tilt = self.pan + self.turn[0] * dt, self.tilt + self.turn[1] * dt
        self.wobble += -self.wobble * dt / 2 + self.r.normal(0, s.gimbal_error_deg * math.sqrt(dt), 2)

    def sensors(self) -> Sensors:
        noise = self.r.normal(0, self.s.tension_noise_n, 4)
        return Sensors(self.out + self.zero, self.tension + noise, self.pan + self.wobble[0], self.tilt + self.wobble[1])

    @property
    def pose(self) -> Pose:
        return Pose(self.p.copy(), self.pan, self.tilt)


class Press(Game):
    """
    A game in which the defence often meets the offence at half court. For 6 to 14 s the ball is dribbled
    and passed there, from one side of the line to the other, each defender close to his man. Now and then
    it is stolen, and the other team is the one held up.
    """

    def __init__(self, rng: np.random.Generator):
        super().__init__(rng)
        self.until, self.again = -1.0, 5.0
        self.place = np.zeros((5, 2))                 # of the offence, from the middle of the court towards its basket

    @property
    def pressing(self) -> bool:
        return self.t < self.until

    def _hold_up(self) -> None:
        r = self.r
        self.until = self.t + r.uniform(6, 14)
        self.place = np.column_stack([r.permutation([-4.5, -2.0, 0.0, 2.5, 6.0]), r.permutation([-5.0, -2.5, 0.0, 2.5, 5.0])])
        self.place[self.holder % 5] = 0.0
        self.next_act = self.t + r.uniform(1, 3)

    def step(self, dt: float) -> None:
        r = self.r
        if not self.pressing:
            super().step(dt)
            if self.t > self.again and self.holder is not None and abs(self.ball[0] - 14) < 2:
                self._hold_up()
            return
        self.t += dt
        self.wander += dt * (-0.4 * self.wander) + math.sqrt(dt) * r.normal(0, 1.6, (10, 2))
        a, d = self.team * 5, 5 - self.team * 5
        goal, pace = np.empty((10, 2)), np.full(10, 4.6)
        goal[a:a + 5] = (14, 7.5) + self.place * (self.way, 1) + self.wander[a:a + 5]
        gap = RIMS[self.way][:2] - self.p[a:a + 5]
        goal[d:d + 5] = self.p[a:a + 5] + 1.2 * gap / np.linalg.norm(gap, axis=1, keepdims=True)
        want = 1.6 * (goal - self.p)
        n = np.linalg.norm(want, axis=1, keepdims=True)
        want *= np.minimum(1, pace[:, None] / np.maximum(n, 1e-6))
        dv = want - self.v
        n = np.linalg.norm(dv, axis=1, keepdims=True)
        self.v += dv * np.minimum(1, 5.0 * dt / np.maximum(n, 1e-6))
        self.p = np.clip(self.p + self.v * dt, (-1, 0.3), (29, 14.7))
        if self.holder is not None:
            h = self.holder
            self.phase += dt * 5.5
            f = self.v[h] / max(np.linalg.norm(self.v[h]), 1.0)
            self.ball = np.array([*(self.p[h] + 0.45 * f + (0.15, -0.25)), 0.12 + 0.85 * abs(math.cos(self.phase))])
            if self.t > self.next_act and r.random() < 0.12:
                self._turnover(d + int(np.argmin(np.linalg.norm(self.p[d:d + 5] - self.p[h], axis=1))), 0.7)
                self.place = self.place * (-1, 1)     # everybody stays about where he is
                self.next_act = self.t + r.uniform(1, 3)
            elif self.t > self.next_act:
                m = self._mate()
                self.ball[2] = 1.4
                T = max(np.linalg.norm(self.p[m] - self.p[h]) / r.uniform(8, 13), 0.15)
                self._throw(np.array([*(self.p[m] + self.v[m] * T), 1.3]), T, m)
                self.next_act = self.t + T + r.uniform(0.8, 3.5)
        else:
            p0, v0, t0, t1, to = self.flight
            s = min(self.t, t1) - t0
            self.ball = p0 + v0 * s - (0, 0, G * s * s / 2)
            if self.t >= t1:
                self.flight, self.holder = None, to
        if not self.pressing:
            self.shot_clock, self.again = self.t + r.uniform(5, 15), self.t + r.uniform(5, 20)


class World(Side):
    """What the camera can see of a game."""

    def __init__(self, seed: int, setup: Setup):
        self.r = np.random.default_rng([seed, 1])
        self.g = (Press if setup.press else Game)(np.random.default_rng([seed, 0]))
        self.s = setup
        r, n, b = self.r, setup.spectators, setup.spare_balls
        self.crowd = np.column_stack([r.uniform(0, 28, n), r.uniform(16.2, 17.2, n)])
        self.spares = np.column_stack([r.uniform(2, 26, b), r.uniform(15.8, 16.8, b), np.full(b, 0.12)])

    def look(self, view: View, pose: Pose, turn_dps: float, expect) -> Tuple[list, list]:
        """Ball finds and people boxes in the picture taken now."""
        r, finds, self.eye = self.r, [], pose.eye
        at, side = (pose.pan, pose.tilt), 208 if expect is not None else 1e9
        for p in [self.g.ball, *self.spares]:
            az, el, dist = direction(pose.eye, p)
            u, v = view.pixel(az, el, *at)
            if not view.inside(u, v):
                continue
            rad = view.f * 0.12 / dist
            blur = turn_dps * self.s.exposure_s * view.f * math.pi / 180
            width = 2 * rad * (1 if expect is not None else 0.5) / (1 + (blur / (2 * rad)) ** 2)
            seen = r.random() < np.interp(width, WIDTH, FOUND) * self.s.find_scale and not self.hidden(p)
            if expect is not None and max(abs(u - expect[0]), abs(v - expect[1])) > side:
                seen = False
            if seen:
                finds.append(Detection(u + r.normal(0, 1), v + r.normal(0, 1), rad * r.uniform(0.75, 1.25)))
        for _ in range(r.poisson(self.s.false_per_frame)):
            u, v = r.uniform(0, view.w), r.uniform(0, view.h)
            if expect is not None:
                u, v = expect[0] + r.uniform(-side, side), expect[1] + r.uniform(-side, side)
            finds.append(Detection(u, v, r.uniform(6, 20)))
        boxes = []
        for p in [*self.g.p, *self.crowd]:
            u, v0 = view.pixel(*direction(pose.eye, (*p, 0.0))[:2], *at)
            _, v1 = view.pixel(*direction(pose.eye, (*p, 1.8))[:2], *at)
            if 0 <= u < view.w and v0 > 0 and v1 < view.h and r.random() < 0.85:
                h = (v0 - v1) * r.uniform(0.95, 1.03)
                boxes.append((u - h / 5, max(v1, 0), u + h / 5, min(v1 + h, view.h)))
        return finds, boxes


COLUMNS = ("t", "x", "y", "z", "pan", "tilt", "ball_u", "ball_v", "players", "speed", "turn", "tmin", "tmax",
           "off_path", "ball_px", "ball_x", "half", "press")


def play(seed: int, seconds: float = 120.0, cfg: Optional[Config] = None, setup: Optional[Setup] = None,
         mode: str = "director") -> np.ndarray:
    """One game. mode: director, or fixed (stays at half court). One row of COLUMNS per control step."""
    cfg, setup = cfg or Config(), setup or Setup()
    cam = OverheadCamera(cfg, detect=False)
    if mode == "fixed":
        cam.director.update = lambda *a, **k: Order((0, 0), "nothing")
    w, plant = World(seed, setup), Plant(cfg, setup, np.random.default_rng([seed, 2]))
    view, dt = cam.view, 1 / HZ
    waiting: List = []
    next_picture, rows, before = 0.0, [], None
    for i in range(int(seconds * HZ)):
        t = i * dt
        w.g.step(dt)
        cmd = cam.control(t, plant.sensors())
        plant.step(cmd.line_speeds, cmd.pan_dps, cmd.tilt_dps, dt)
        pose = plant.pose
        turn = float(np.linalg.norm(plant.turn))
        if t >= next_picture:
            next_picture = max(next_picture + 1 / setup.fps, t)
            expect = cam.expect(t)
            finds, boxes = w.look(view, pose, turn, expect)
            waiting.append((t + setup.latency_s, t, finds, boxes if cam._frame % cfg.track.people_every == 0 else None, expect))
        if waiting and waiting[0][0] <= t:
            _, tp, finds, boxes, expect = waiting.pop(0)
            cam.take(tp, finds, boxes, expect)
        at = (pose.pan, pose.tilt)
        az, el, dist = direction(pose.eye, w.g.ball)
        bu, bv = view.share(az, el, *at)
        seen = [max(map(abs, view.share(*direction(pose.eye, (*p, 1.0))[:2], *at))) < 1 for p in w.g.p]
        tension = plant.tension
        off = np.linalg.norm(cam.path.p - pose.eye) if cam.path is not None else 0.0
        rows.append((t, *pose.eye, *at, bu, bv, np.mean(seen), np.linalg.norm(plant.v), turn, tension.min(), tension.max(),
                     off, 2 * view.f * 0.12 / dist, w.g.ball[0], cam.director.half,
                     getattr(w.g, "pressing", False)))
        if cam.fault:
            raise RuntimeError(f"game {seed}, {t:.2f} s: {cam.fault}")
    return np.array(rows)


def score(rows: np.ndarray) -> dict:
    q = {k: rows[:, i] for i, k in enumerate(COLUMNS)}
    minutes = len(rows) / HZ / 60
    out = np.maximum(abs(q["ball_u"]), abs(q["ball_v"]))
    moving = (q["speed"] > 0.15) | (q["turn"] > 1.0)
    # pauses shorter than 0.3 s are part of the same move
    gap = int(0.3 * HZ)
    still = np.convolve(~moving, np.ones(gap), "valid") >= gap
    moves = np.sum(~still[1:] & still[:-1])
    gone = longest = 0
    for o in out > 1:
        gone = gone + 1 if o else 0
        longest = max(longest, gone)
    return {"ball in picture %": 100 * np.mean(out < 1),
            "longest without ball s": longest / HZ,
            "players in picture %": 100 * np.mean(q["players"]),
            "camera still %": 100 * np.mean(~moving),
            "camera not turning %": 100 * np.mean(q["turn"] <= 1.0),
            "moves /min": moves / minutes,
            "degrees turned /min": np.sum(q["turn"]) / HZ / minutes,
            "metres flown /min": np.sum(q["speed"]) / HZ / minutes,
            "ball width px": float(np.median(q["ball_px"])),
            "top speed m/s": q["speed"].max(),
            "off planned path cm": 100 * q["off_path"][HZ:].max(),
            "lowest pull N": q["tmin"][HZ:].min(),
            "highest pull N": q["tmax"].max()}


def _job(a):
    seed, seconds, cfg, setup, mode = a
    return score(play(seed, seconds, cfg, setup, mode))


def trial(seeds, seconds: float = 120.0, cfg: Optional[Config] = None, setup: Optional[Setup] = None,
          mode: str = "director") -> dict:
    """Mean of every score over the games; for the pull, the worst."""
    with ProcessPoolExecutor() as ex:
        s = list(ex.map(_job, [(k, seconds, cfg, setup, mode) for k in seeds]))
    worst = {"lowest pull N": min, "highest pull N": max, "off planned path cm": max, "top speed m/s": max}
    return {k: float(worst.get(k, np.mean)([q[k] for q in s])) for k in s[0]}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--games", type=int, default=40)
    ap.add_argument("--seconds", type=float, default=120)
    ap.add_argument("--first", type=int, default=1000)
    ap.add_argument("--press", action="store_true", help="games where the defence holds play up at half court")
    ap.add_argument("--config", help="score your own settings, such as those from tools/overhead_planner.html")
    a = ap.parse_args()
    each = Config().director.right
    if a.config:
        kinds = {"yours": (load_config(a.config), "director")}
    else:
        kinds = {"half court": (Config(), "fixed"), "1 angle": (Config(), "director"),
                 f"{len(each)} angles": (Config(), "director")}
        kinds["1 angle"][0].director.right = each[:1]
    res = {k: trial(range(a.first, a.first + a.games), a.seconds, cfg, Setup(press=a.press), mode) for k, (cfg, mode) in kinds.items()}
    print(f"{'':28}" + "".join(f"{m:>12}" for m in res))
    for k in next(iter(res.values())):
        print(f"{k:28}" + "".join(f"{res[m][k]:12.1f}" for m in res))


if __name__ == "__main__":
    main()
