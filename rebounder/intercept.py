"""
intercept.py

Where should the robot meet the ball, and what should the wheels do now?

The pocket sits on the floor, so the ball can only be taken when it is low
enough to pass under the roller, slow enough relative to the pocket, and
coming in through the front. The planner walks along the predicted path and
picks the EARLIEST point where one of two moves works:

  * "wait"  - get in front of the ball, turn to face it, let it roll in
  * "chase" - drive straight through the ball, a little faster than it rolls

If neither works anywhere on the path the ball is too fast to catch for now,
and the robot heads for the point it is least late for ("pursue"). Friction
does the rest.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

from passer.physics import G

from .config import Config
from .nav import Navigator, Scene


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


@dataclass
class Plan:
    mode: str                        # wait | chase | pursue | look
    t: float                         # seconds from now until the ball is taken
    ball: Tuple[float, float]        # where that happens
    goal: Tuple[float, float]        # axle position at that moment
    heading: float                   # rad
    speed: float                     # robot speed at that moment


def travel_time(d, v0, v1, vmax, a):
    """Time to cover d from speed v0, ending at v1 (arrays ok)."""
    v0 = np.clip(v0, 0.0, vmax)
    vp = np.minimum(vmax, np.sqrt(np.maximum(a * d + (v0 ** 2 + v1 ** 2) / 2, 1e-9)))
    vp = np.maximum(vp, np.maximum(v0, v1))
    cruise = np.maximum(d - (2 * vp ** 2 - v0 ** 2 - v1 ** 2) / (2 * a), 0.0)
    return (2 * vp - v0 - v1) / a + cruise / np.maximum(vp, 1e-6)


def turn_time(da, w, alpha):
    da = np.abs(da)
    return np.where(da < w * w / alpha, 2 * np.sqrt(da / alpha), da / w + w / alpha)


def plan(path: np.ndarray, pose: Tuple[float, float, float], speed: float, cfg: Config,
         player: Optional[Tuple[float, float]] = None,
         scene: Optional[Scene] = None) -> Optional[Plan]:
    """
    path: predicted ball states from BallDynamics.path, starting NOW.
    pose: robot axle x, y, heading. scene: boundary and obstacles, by default
    the fixed ones. Returns None if the ball never gets low where the robot may
    take it.
    """
    rc, pc = cfg.robot, cfg.planner
    t = np.arange(len(path)) * pc.dt
    scene = scene or Navigator(cfg).scene(0.0)
    b = scene.settle(path[:, :2])
    v = np.where(b == path[:, :2], path[:, 3:5], 0.0)
    vb = np.linalg.norm(v, axis=1)
    here = np.array(pose[:2])

    ok = path[:, 2] <= rc.max_ball_z
    # The ball has to stay low while it passes from funnel to pocket.
    ok &= np.append(path[1:, 2], path[-1, 2]) <= rc.max_ball_z
    if player is not None:
        ok &= np.linalg.norm(b - np.array(player), axis=1) > pc.player_keepout_m
    if not ok.any():
        return None

    def reach(goal):
        """Is each goal free to stand on, and how much further is it because of a detour?"""
        block = scene.gaps(np.broadcast_to(here, goal.shape), goal) < 0
        return scene.free(goal), np.where(block, 1.2 * scene.lines[:, 4], 0.0).max(1)

    to_ball = np.arctan2(b[:, 1] - here[1], b[:, 0] - here[0])
    best = None

    # wait: face the incoming ball (a stopped ball has no direction: come as we are)
    face = np.where(vb > 0.1, np.arctan2(-v[:, 1], -v[:, 0]), to_ball)
    goal = b - rc.mouth_m * np.column_stack([np.cos(face), np.sin(face)])
    d = goal - here
    free, detour = reach(goal)
    dist = np.linalg.norm(d, axis=1) + detour
    drive = np.where(dist > 0.05, np.arctan2(d[:, 1], d[:, 0]), pose[2])
    first = wrap(drive - pose[2])
    need = (turn_time(first, rc.w_max, rc.alpha_max)
            + travel_time(dist, speed * np.cos(first), 0.0, rc.v_max, rc.a_max)
            + turn_time(wrap(face - drive), rc.w_max, rc.alpha_max) + rc.margin_s)
    k = np.flatnonzero(ok & free & (vb < rc.max_closing_mps) & (vb > 0.1) & (need <= t))
    if len(k):
        i = k[0]
        best = Plan("wait", float(t[i]), tuple(b[i]), tuple(goal[i]), float(face[i]), 0.0)

    # chase: arrive along the line robot -> ball, slightly faster than the ball
    h = np.column_stack([np.cos(to_ball), np.sin(to_ball)])
    along = np.sum(v * h, axis=1)
    across = np.abs(v[:, 0] * h[:, 1] - v[:, 1] * h[:, 0])
    v_end = np.clip(along + 0.5, 0.3, rc.v_max)
    closing = v_end - along
    free, detour = reach(b - rc.mouth_m * h)
    dist = np.maximum(np.linalg.norm(b - here, axis=1) - rc.mouth_m, 0.0) + detour
    first = wrap(to_ball - pose[2])
    need = (turn_time(first, rc.w_max, rc.alpha_max)
            + travel_time(dist, speed * np.cos(first), v_end, rc.v_max, rc.a_max))

    def chase(i: int, mode: str) -> Plan:
        return Plan(mode, float(max(t[i], need[i])), tuple(b[i]),
                    tuple(b[i] - rc.mouth_m * h[i]), float(to_ball[i]), float(v_end[i]))

    k = np.flatnonzero(ok & free & (across < rc.max_lateral_mps) & (closing > 0.2)
                       & (closing < rc.max_closing_mps) & (need <= t))
    if len(k) and (best is None or t[k[0]] < best.t):
        best = chase(k[0], "chase")
    if best is None:                 # can't be done yet: cut the ball off as best we can
        k = np.flatnonzero(ok & free)
        if len(k):
            best = chase(k[np.argmin((need - t)[k])], "pursue")
    if ok[-1] and not free[-1] and (best is None or best.mode == "pursue"):
        # It ends up with something between it and us: come from another side.
        a = np.arange(16) * math.pi / 8
        goals = b[-1] - rc.mouth_m * np.column_stack([np.cos(a), np.sin(a)])
        free, detour = reach(goals)
        cost = np.where(free, np.linalg.norm(goals - here, axis=1) + detour, np.inf)
        i = int(np.argmin(cost))
        if free[i]:
            best = Plan("chase", float(max(t[-1], cost[i] / rc.v_max)), tuple(b[-1]),
                        tuple(goals[i]), float(a[i]), 0.3)
        elif best is None:           # e.g. behind a bench: a closer look may show a way
            goal = scene.beside(b[-1])
            d = b[-1] - goal
            best = Plan("look", float(t[-1]), tuple(b[-1]), tuple(goal), math.atan2(d[1], d[0]), 0.0)
    return best


def drive(plan_: Optional[Plan], pose: Tuple[float, float, float], ball: np.ndarray,
          cfg: Config, nav: Navigator, t: float) -> Tuple[float, float]:
    """
    Wheel command (v m/s, w rad/s) for this instant. `ball` is the current
    ball state; close to a low ball the robot steers on it directly.
    """
    if plan_ is None:
        return 0.0, 0.0
    rc = cfg.robot
    x, y, th = pose
    h = np.array([math.cos(th), math.sin(th)])

    rel = ball[:2] - np.array([x, y])
    r = float(np.linalg.norm(rel))
    apex = ball[2] + ball[5] ** 2 / (2 * G)
    low = apex < rc.max_ball_z + 0.05
    if low and r < rc.mouth_m + 0.6 and nav.clear(
            pose[:2], np.array([x, y]) + rel * max(1 - rc.mouth_m / max(r, 1e-6), 0.0), t):
        vb = ball[3:5]
        lead = max(r - rc.pocket_m, 0.0) / rc.max_closing_mps
        aim = rel + vb * min(lead, 0.4)
        err = float(wrap(math.atan2(aim[1], aim[0]) - th))
        along = float(vb @ h)
        v = along + 0.6 if along > -0.3 else 0.0   # rolling at us: hold still
        return float(np.clip(v, 0, rc.v_max)) * max(0.0, math.cos(2 * err)), \
            float(np.clip(5 * err, -rc.w_max, rc.w_max))

    d = np.array(plan_.goal) - np.array([x, y])
    dist = float(np.linalg.norm(d))
    if dist >= 0.10:
        way = nav.way(t, pose, plan_.goal)
        if way is None:              # somebody is standing there: wait for them to move
            return 0.0, 0.0
        if np.linalg.norm(way - plan_.goal) > 1e-6:
            d = way - np.array([x, y])
    if dist < 0.10:                  # in place: face the way the ball comes, or the ball
        face = plan_.heading if plan_.mode == "wait" else math.atan2(rel[1], rel[0])
        err = float(wrap(face - th))
        return 0.0, float(np.clip(5 * err, -rc.w_max, rc.w_max))
    err = float(wrap(math.atan2(d[1], d[0]) - th))
    v = math.sqrt(plan_.speed ** 2 + 2 * 0.8 * rc.a_max * dist)
    v = min(v, rc.v_max) * max(0.0, math.cos(err)) ** 3
    if not low and r < 2.0 and rel @ h > 0.3 * r:
        # Still bouncing over the pocket: follow at a distance, don't bump it away.
        v = min(v, max(0.0, float(ball[3:5] @ h) + 1.5 * (r - rc.mouth_m - 0.4)))
    return v, float(np.clip(4 * err, -rc.w_max, rc.w_max))
