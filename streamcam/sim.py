"""
sim.py

Made-up basketball games to try the camera on, and a score for how it did.

    python -m streamcam.sim [--games 40] [--seconds 120]

Ten players and a ball: bringing it up, dribbling, passing, driving, shots,
rebounds, steals, fast breaks. The court is 28 x 15 m, x along it, y from the
camera's side to the far side; the camera stands off the middle of the near
sideline. The ball is hidden behind players, missed at the rate measured for
the network (worse in a blurred picture), and now and then something else is
taken for a ball. Spectators and spare balls are around the court.
"""

from __future__ import annotations

import argparse
import math
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np

from rebounder.tracker import Detection

from .camera import StreamCamera
from .config import Config

G = 9.81
SPOTS = np.array([[19.0, 7.5], [21.5, 1.5], [21.5, 13.5], [26.5, 1.2], [26.0, 10.5]])   # attack to the right
RIMS = {1: np.array([26.42, 7.5, 3.05]), -1: np.array([1.58, 7.5, 3.05])}


class Game:
    def __init__(self, rng: np.random.Generator):
        self.r = rng
        self.t = 0.0
        self.p = np.column_stack([rng.uniform(9, 19, 10), rng.uniform(2, 13, 10)])
        self.v = np.zeros((10, 2))
        self.team = int(rng.integers(2))              # in possession; team 0 attacks +x
        self.holder: Optional[int] = self.team * 5
        self.phase = rng.uniform(0, 6)
        self.ball = np.array([14.0, 7.5, 1.0])
        self.vel = np.zeros(3)
        self.flight: Optional[Tuple] = None           # (from, velocity, start, end, to)
        self.loose = False
        self.next_act = 1.5
        self.shot_clock = rng.uniform(7, 20)
        self.fast = False
        self.dead = 0.0
        self.wander = rng.normal(0, 1, (10, 2))

    @property
    def way(self) -> int:
        return 1 if self.team == 0 else -1

    def _mate(self) -> int:
        a = self.team * 5
        return int(self.r.choice([i for i in range(a, a + 5) if i != self.holder]))

    def _throw(self, to: np.ndarray, T: float, target) -> None:
        v = (to - self.ball) / T
        v[2] += G * T / 2
        self.flight = (self.ball.copy(), v, self.t, self.t + T, target)
        self.holder = None

    def _turnover(self, who: int, fast: float) -> None:
        self.team, self.holder, self.loose = who // 5, who, False
        self.fast = bool(self.r.random() < fast)
        self.shot_clock = self.t + (self.r.uniform(3.5, 6) if self.fast else self.r.uniform(9, 22))
        self.next_act = self.t + self.r.uniform(0.6, 2)

    def step(self, dt: float) -> None:
        r, self.t = self.r, self.t + dt
        # where everybody wants to be
        self.wander += dt * (-0.4 * self.wander) + math.sqrt(dt) * r.normal(0, 1.1, (10, 2))
        spots = SPOTS + 0.0
        if self.way < 0:
            spots[:, 0] = 28 - spots[:, 0]
        goal = np.empty((10, 2))
        a, d = self.team * 5, 5 - self.team * 5
        goal[a:a + 5] = spots
        rim = RIMS[self.way][:2]
        goal[d:d + 5] = spots + 0.28 * (rim - spots)
        goal += self.wander
        pace = np.full(10, 6.8 if self.fast else 4.6)
        pace[d:d + 5] += 0.3
        if self.holder is not None:
            pace[self.holder] -= 0.6
            if self.shot_clock - self.t < 1.5:
                goal[self.holder] = rim - (self.way * 1.2, 0)       # drive
        if self.loose:
            near = np.argsort(np.linalg.norm(self.p - self.ball[:2], axis=1))[:3]
            goal[near] = self.ball[:2] + self.vel[:2] * 0.3
            pace[near] = 5.5
        if self.dead > self.t:
            pace[:] = 1.6
        want = 1.6 * (goal - self.p)
        n = np.linalg.norm(want, axis=1, keepdims=True)
        want *= np.minimum(1, pace[:, None] / np.maximum(n, 1e-6))
        dv = want - self.v
        n = np.linalg.norm(dv, axis=1, keepdims=True)
        self.v += dv * np.minimum(1, 5.0 * dt / np.maximum(n, 1e-6))
        self.p = np.clip(self.p + self.v * dt, (-1, -0.5), (29, 15.5))

        if self.holder is not None:
            h = self.holder
            f = self.v[h] / max(np.linalg.norm(self.v[h]), 1.0)
            self.phase += dt * 5.5
            z = 0.12 + 0.85 * abs(math.cos(self.phase))
            self.ball = np.array([*(self.p[h] + 0.45 * f + (0.15, -0.25)), z])
            if self.dead > self.t or self.t < self.next_act:
                return
            if self.t > self.shot_clock and np.linalg.norm(self.p[h] - rim) < 8.5:
                self.ball[2] = 2.2
                T = 0.75 + 0.06 * np.linalg.norm(self.p[h] - rim)
                miss = r.random() < 0.6
                to = RIMS[self.way] + ((r.normal(0, 0.2, 3) * (1, 1, 0)) if miss else 0)
                self._throw(to, T, "miss" if miss else "goal")
            elif r.random() < 0.06:
                self._turnover(int(r.integers(d, d + 5)) if self.holder < 0 else
                               d + int(np.argmin(np.linalg.norm(self.p[d:d + 5] - self.p[h], axis=1))), 0.7)
            else:
                m = self._mate()
                self.ball[2] = 1.4
                L = np.linalg.norm(self.p[m] - self.p[h])
                T = max(L / r.uniform(8, 13), 0.15)
                self._throw(np.array([*(self.p[m] + self.v[m] * T), 1.3]), T, m)
                self.next_act = self.t + T + r.uniform(0.5, 3.0)
        elif self.flight is not None:
            p0, v0, t0, t1, target = self.flight
            s = min(self.t, t1) - t0
            self.ball = p0 + v0 * s - (0, 0, G * s * s / 2)
            if self.t >= t1:
                self.flight = None
                if target == "miss":
                    self.vel = np.array([-self.way * r.uniform(0.3, 3.5), r.normal(0, 2), r.uniform(0.5, 3)])
                    self.loose = True
                elif target == "goal":
                    self.vel, self.loose = np.array([0.0, 0.0, -2.0]), True
                    self.dead = self.t + r.uniform(1.5, 3)
                else:
                    self.holder = target
        elif self.loose:
            self.vel[2] -= G * dt
            self.ball = self.ball + self.vel * dt
            if self.ball[2] < 0.12:
                self.ball[2], self.vel = 0.12, self.vel * (0.8, 0.8, -0.7)
            self.ball[:2] = np.clip(self.ball[:2], (-1, -0.5), (29, 15.5))
            near = np.linalg.norm(self.p - self.ball[:2], axis=1)
            if self.dead <= self.t:
                who = int(np.argmin(near))
                if self.dead > 0 and self.t - self.dead < 0.5:      # after a goal: the other team
                    who = d + int(np.argmin(near[d:d + 5]))
                    self.p[who] = self.p[who] + 0.0
                    if near[who] < 1.5 or self.t - self.dead > 0.4:
                        self._turnover(who, 0.15)
                elif near[who] < 0.7 and self.ball[2] < 2.6:
                    self._turnover(who, 0.45 if who // 5 != self.team else 0.0)


# Share of balls found in real photos by apparent width (px): 553 held-out photos, docs/rebounder.md
WIDTH, FOUND = [4, 6, 8, 10, 12, 20, 30, 50], [0.0, 0.04, 0.33, 0.67, 0.83, 0.89, 0.94, 0.96]


@dataclass
class Setup:
    """Where the camera stands and what can go wrong."""
    back_m: float = 6.0              # behind the sideline
    height_m: float = 2.6
    fps: float = 10.0                # pictures that get looked at
    latency_s: float = 0.12          # from the picture to its result
    false_per_frame: float = 0.10
    spare_balls: int = 2
    spectators: int = 14
    exposure_s: float = 1 / 250
    motor_gain: float = 1.0          # the motor really turns this much for 1 deg asked
    motor_lag_s: float = 0.05
    find_scale: float = 1.0          # find the ball less often than the network does in photos


class World:
    """What the camera can see of a game."""

    def __init__(self, seed: int, cfg: Config, setup: Setup):
        self.r = np.random.default_rng([seed, 1])
        self.g = Game(np.random.default_rng([seed, 0]))
        self.s, self.cfg = setup, cfg
        self.eye = np.array([14.0, -setup.back_m, setup.height_m])
        r, n = self.r, setup.spectators
        self.crowd = np.column_stack([r.uniform(0, 28, n), r.uniform(16.2, 17.2, n)])
        self.spares = np.column_stack([r.uniform(2, 26, setup.spare_balls), r.uniform(15.8, 16.8, setup.spare_balls),
                                       np.full(setup.spare_balls, 0.12)])

    def direction(self, p) -> Tuple[float, float, float]:
        d = np.asarray(p, float) - self.eye
        flat = math.hypot(d[0], d[1])
        return math.degrees(math.atan2(d[0], d[1])), math.degrees(math.atan2(d[2], flat)), float(np.linalg.norm(d))

    def hidden(self, ball: np.ndarray) -> bool:
        a, d = self.eye, ball - self.eye
        L2 = d[0] ** 2 + d[1] ** 2
        for i, p in enumerate(self.g.p):
            k = ((p - a[:2]) @ d[:2]) / L2
            if 0 < k < 0.99 - 0.1 / math.sqrt(L2):
                near = a + k * d
                if np.linalg.norm(near[:2] - p) < 0.24 and near[2] < 1.85:
                    return True
        return False

    def look(self, view, pan: float, speed: float, expect) -> Tuple[list, list]:
        """Ball finds and people boxes in the picture taken now."""
        r, finds = self.r, []
        side = 208 if expect is not None else 1e9
        for k, p in enumerate([self.g.ball, *self.spares]):
            az, el, dist = self.direction(p)
            u, v = view.pixel(az, el, pan)
            if not (0 <= u < view.w and 0 <= v < view.h):
                continue
            rad = view.f * 0.12 / dist
            blur = abs(speed) * self.s.exposure_s * view.f * math.pi / 180
            width = 2 * rad * (1 if expect is not None else 0.5) / (1 + (blur / (2 * rad)) ** 2)
            seen = r.random() < np.interp(width, WIDTH, FOUND) * self.s.find_scale and not self.hidden(p)
            if expect is not None and max(abs(u - expect[0]), abs(v - expect[1])) > side:
                seen = False
            if seen:
                finds.append(Detection(u + r.normal(0, 1), v + r.normal(0, 1), rad * r.uniform(0.9, 1.1)))
        for _ in range(r.poisson(self.s.false_per_frame)):
            u, v = r.uniform(0, view.w), r.uniform(0, view.h)
            if expect is not None:
                u, v = expect[0] + r.uniform(-side, side), expect[1] + r.uniform(-side, side)
            finds.append(Detection(u, v, r.uniform(6, 14)))
        boxes = []
        for p in [*self.g.p, *self.crowd]:
            az, el, dist = self.direction([*p, 0.9])
            u, v = view.pixel(az, el, pan)
            h = view.f * 1.8 / dist
            if 0 <= u < view.w and r.random() < 0.85:
                boxes.append((u - h / 6, v - h / 2, u + h / 6, v + h / 2))
        return finds, boxes


class Chaser:
    """For comparison: turn towards the ball, faster the further off it is. Stop when it is not seen."""

    def __init__(self, cam: StreamCamera):
        self.cam, self.speed = cam, 0.0

    def control(self, now: float) -> float:
        cmd = self.cam.control(now)
        b = self.cam.picker.ball
        want = 0.0
        if b is not None and now - b.seen < 0.4:
            m = self.cam.cfg.motor
            want = min(max(3.0 * (b.x[0, 0] - cmd.pan_deg), -m.max_speed_dps), m.max_speed_dps)
        step = self.cam.cfg.motor.max_accel_dps2 / 30
        self.speed += min(max(want - self.speed, -step), step)
        self.cam._sent[-1] = (now, self.speed)
        return self.speed


def play(seed: int, seconds: float = 120.0, cfg: Optional[Config] = None, setup: Optional[Setup] = None,
         mode: str = "director") -> np.ndarray:
    """
    One game. mode: director, chaser, or fixed (never turns).
    One row for every 1/30 s: t, true pan, speed, ball bearing, middle of the
    players, tracked bearing (nan: none), share of the players in the picture.
    """
    cfg, setup = cfg or Config(), setup or Setup()
    cam = StreamCamera(cfg, detect=False)
    chaser = Chaser(cam)
    w = World(seed, cfg, setup)
    dt, pan, speed = 1 / 30, 0.0, 0.0
    waiting: List = []
    next_picture, sent, rows = 0.0, 0.0, []
    for i in range(int(seconds / dt)):
        t = i * dt
        w.g.step(dt)
        pan += speed * dt
        if t >= next_picture:
            next_picture = max(next_picture + 1 / setup.fps, t)
            expect = cam.expect(t)
            finds, boxes = w.look(cam.view, pan, speed, expect)
            waiting.append((t + setup.latency_s, t, finds, boxes if cam._frame % cfg.track.people_every == 0 else None, expect))
        if waiting and waiting[0][0] <= t:
            _, tp, finds, boxes, expect = waiting.pop(0)
            cam.take(tp, finds, boxes, expect)
        if mode == "fixed":
            sent = 0.0
        else:
            sent = chaser.control(t) if mode == "chaser" else cam.control(t).speed_dps
        speed += (setup.motor_gain * sent - speed) * min(1.0, dt / setup.motor_lag_s)
        b, az = cam.picker.ball, np.array([w.direction([*p, 1.0])[0] for p in w.g.p])
        rows.append((t, pan, speed, w.direction(w.g.ball)[0], np.median(az),
                     b.at(t)[0] if b is not None else np.nan, np.mean(abs(az - pan) < cam.view.half_deg)))
    return np.array(rows)


def score(rows: np.ndarray, half: float) -> dict:
    off = abs(rows[:, 3] - rows[:, 1])
    v, minutes = rows[:, 2], len(rows) / 1800
    turning = abs(v) > 1.0
    way = np.sign(v[turning])
    gone, longest = 0, 0
    for o in off > half:
        gone = gone + 1 if o else 0
        longest = max(longest, gone)
    known = ~np.isnan(rows[:, 5])
    return {"ball in picture %": 100 * np.mean(off < half),
            "ball in middle 70% %": 100 * np.mean(off < 0.7 * half),
            "longest without ball s": longest / 30,
            "players in picture %": 100 * np.mean(rows[:, 6]),
            "camera still %": 100 * np.mean(~turning),
            "moves /min": np.sum(turning[1:] & ~turning[:-1]) / minutes,
            "degrees turned /min": np.sum(abs(np.diff(rows[:, 1]))) / minutes,
            "changes of direction /min": np.sum(way[1:] != way[:-1]) / minutes,
            "mean acceleration deg/s2": float(np.mean(abs(np.diff(v))) * 30),
            "ball direction 5 deg off %": 100 * np.mean(known & (abs(rows[:, 5] - rows[:, 3]) > 5))}


def _job(a):
    seed, seconds, cfg, setup, mode = a
    return score(play(seed, seconds, cfg, setup, mode), cfg.view.hfov_deg / 2)


def trial(seeds, seconds: float = 120.0, cfg: Optional[Config] = None, setup: Optional[Setup] = None,
          mode: str = "director") -> dict:
    """Mean of every score over the games."""
    cfg, setup = cfg or Config(), setup or Setup()
    with ProcessPoolExecutor() as ex:
        s = list(ex.map(_job, [(k, seconds, cfg, setup, mode) for k in seeds]))
    return {k: float(np.mean([q[k] for q in s])) for k in s[0]}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--games", type=int, default=40)
    ap.add_argument("--seconds", type=float, default=120)
    ap.add_argument("--first", type=int, default=1000)
    a = ap.parse_args()
    res = {m: trial(range(a.first, a.first + a.games), a.seconds, mode=m) for m in ("fixed", "chaser", "director")}
    print(f"{'':28}" + "".join(f"{m:>10}" for m in res))
    for k in res["fixed"]:
        print(f"{k:28}" + "".join(f"{res[m][k]:10.1f}" for m in res))


if __name__ == "__main__":
    main()
