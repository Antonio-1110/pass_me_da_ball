"""
nav.py

Keep the robot inside its boundary and off the hoop's stand, benches and people.

Everything to stay away from is a thick line on the floor: x0, y0, x1, y1 and
a radius. A post is a line of no length, a bench is one line, and so is each
side of the boundary. Fixed things come from the config, in court coordinates.
People come from the camera: a person's feet are on the floor, so the bottom
of their box in the picture gives their position.

Two layers:
  way()    the next point to drive to, on the shortest route round everything
  limit()  brake for whatever is straight ahead, whatever the route says

This is not a safety system. The camera sees no floor nearer than 0.9 m and
nothing behind it. A real robot also needs a bumper switch or range sensors
that cut the motors by themselves.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np

from .config import Config
from .geometry import Camera

Pose = Tuple[float, float, float]
Box = Tuple[float, float, float, float]      # left, top, right, bottom (raw pixels)


def _to_line(p, a, b):
    """Nearest points to p on the lines a-b (all broadcast against each other)."""
    d = b - a
    s = np.sum((p - a) * d, axis=-1) / np.maximum(np.sum(d * d, axis=-1), 1e-12)
    return a + np.clip(s, 0, 1)[..., None] * d


def _side(a, b, c):
    return (b[..., 0] - a[..., 0]) * (c[..., 1] - a[..., 1]) - (b[..., 1] - a[..., 1]) * (c[..., 0] - a[..., 0])


class Area:
    """The polygon the robot may drive in."""

    def __init__(self, corners):
        self.a = np.array(corners, float).reshape(-1, 2)
        self.b = np.roll(self.a, -1, axis=0)

    def inside(self, P) -> np.ndarray:
        P = np.atleast_2d(np.asarray(P, float))[:, None]
        a, b = self.a, self.b
        cross = (a[:, 1] > P[..., 1]) != (b[:, 1] > P[..., 1])
        dy = np.where(a[:, 1] == b[:, 1], 1.0, b[:, 1] - a[:, 1])
        x = a[:, 0] + (P[..., 1] - a[:, 1]) * (b[:, 0] - a[:, 0]) / dy
        return (cross & (P[..., 0] < x)).sum(1) % 2 == 1

    def clip(self, P) -> np.ndarray:
        """Points outside move to the nearest point on the edge."""
        P = np.atleast_2d(np.asarray(P, float))
        near = _to_line(P[:, None], self.a, self.b)
        k = np.argmin(np.linalg.norm(near - P[:, None], axis=2), axis=1)
        return np.where(self.inside(P)[:, None], P, near[np.arange(len(P)), k])

    def lines(self, r: float) -> np.ndarray:
        return np.column_stack([self.a, self.b, np.full(len(self.a), r)])


class Scene:
    """What to stay clear of at one moment, as seen by a point robot (its axle)."""

    def __init__(self, area: Area, lines: np.ndarray, solid: Optional[np.ndarray] = None):
        """solid: the fixed things at their real size, where a ball can't be either."""
        self.area, self.lines = area, lines
        self.solid = np.zeros((0, 5)) if solid is None else solid

    def gaps(self, p, q) -> np.ndarray:
        """(N, M): how far each stretch p-q stays from the edge of each thing. < 0: too close."""
        p, q = np.atleast_2d(p)[:, None], np.atleast_2d(q)[:, None]
        a, b, r = self.lines[:, :2], self.lines[:, 2:4], self.lines[:, 4]
        d = np.min([np.linalg.norm(_to_line(p, a, b) - p, axis=2), np.linalg.norm(_to_line(q, a, b) - q, axis=2),
                    np.linalg.norm(_to_line(a, p, q) - a, axis=2), np.linalg.norm(_to_line(b, p, q) - b, axis=2)],
                   axis=0)
        cross = (_side(p, q, a) * _side(p, q, b) < 0) & (_side(a, b, p) * _side(a, b, q) < 0)
        return np.where(cross, 0.0, d) - r

    def free(self, P) -> np.ndarray:
        """Can the axle stand at each of these points?"""
        return self.area.inside(P) & (self.gaps(P, P) > 0).all(1)

    def settle(self, balls: np.ndarray) -> np.ndarray:
        """
        A ball that seems to be beyond a wall or inside a bench lies against it:
        at 8 m the distance is easily half a metre off.
        """
        b = self.area.clip(balls)
        for x0, y0, x1, y1, r in self.solid:
            near = _to_line(b, np.array([x0, y0]), np.array([x1, y1]))
            d = b - near
            far = np.linalg.norm(d, axis=1, keepdims=True)
            b = np.where(far < r + 0.12, near + d / np.maximum(far, 1e-6) * (r + 0.12), b)
        return b

    def beside(self, goal) -> np.ndarray:
        """The goal, or if the robot can't stand there, a place near it where it can."""
        a = np.arange(16) * math.pi / 8
        rings = np.arange(0.5, 3.1, 0.5)[:, None, None] * np.column_stack([np.cos(a), np.sin(a)])
        P = np.vstack([self.area.clip(goal), self.area.clip(goal) + rings.reshape(-1, 2)])
        return P[np.argmax(self.free(P))]    # the nearest, or the goal itself if nothing is free

    def leaving(self, start) -> "Scene":
        """The same, but where the robot already is counts as far enough away."""
        L = self.lines.copy()
        L[:, 4] = np.minimum(L[:, 4], self.gaps(start, start)[0] + L[:, 4] - 0.01)
        return Scene(self.area, L)

    def route(self, start, goal) -> Optional[List[np.ndarray]]:
        """Corner points of the shortest way round everything, goal last. None: no way."""
        start, goal = np.asarray(start, float), np.asarray(goal, float)
        if not self.area.inside(start)[0]:   # pushed or drifted out: first straight back in
            edge = self.area.clip(start)[0]
            back = edge + (edge - start) / max(np.linalg.norm(edge - start), 1e-9) * 0.5
            rest = self.route(back, goal) if self.area.inside(back)[0] else None
            return None if rest is None else [back, *rest]
        S = self.leaving(start)
        if not S.free(goal)[0]:
            return None
        active = S.gaps(start, goal)[0] < 0
        if not active.any():
            return [goal]
        a = np.arange(8) * math.pi / 4
        ring = np.column_stack([np.cos(a), np.sin(a)]) * 1.02 / math.cos(math.pi / 8)
        while True:                  # only look at the things that turn out to matter
            L = S.lines[active]
            ends = np.vstack([L[:, :2], L[(L[:, :2] != L[:, 2:4]).any(1), 2:4]])
            radius = np.concatenate([L[:, 4], L[(L[:, :2] != L[:, 2:4]).any(1), 4]])
            nodes = (ends[:, None] + ring * radius[:, None, None]).reshape(-1, 2)
            nodes = np.vstack([start, goal, nodes[S.free(nodes)]])
            n = len(nodes)
            i, j = np.triu_indices(n, 1)
            free = (Scene(S.area, L).gaps(nodes[i], nodes[j]) >= 0).all(1)
            W = np.full((n, n), np.inf)
            W[i[free], j[free]] = W[j[free], i[free]] = np.linalg.norm(nodes[i[free]] - nodes[j[free]], axis=1)
            dist, prev, todo = np.full(n, np.inf), np.zeros(n, int), np.ones(n, bool)
            dist[0] = 0.0
            while True:              # Dijkstra
                k = int(np.argmin(np.where(todo, dist, np.inf)))
                if k == 1 or not (todo[k] and np.isfinite(dist[k])):
                    break
                todo[k] = False
                better = dist[k] + W[k] < dist
                dist[better], prev[better] = dist[k] + W[k][better], k
            if not np.isfinite(dist[1]):
                return None
            order = [1]
            while order[-1] != 0:
                order.append(int(prev[order[-1]]))
            points = nodes[order[::-1]]
            hit = (S.gaps(points[:-1], points[1:]) < 0).any(0) & ~active
            if not hit.any():
                return list(points[1:])
            active |= hit


@dataclass
class Person:                        # or a bag, a chair, a dog
    p: np.ndarray
    v: np.ndarray
    t: float
    r: float


class Navigator:
    def __init__(self, cfg: Config):
        self.cfg, self.c = cfg, cfg.nav
        self.area = Area(self.c.boundary)
        self.fixed = np.array([f if len(f) == 5 else (*f[:2], *f) for f in [*self.c.fixed, *cfg.dock.fixed(cfg.dock.margin_m)]], float).reshape(-1, 5)
        self.people: List[Person] = []
        self._route: Optional[List[np.ndarray]] = None
        self._for = (-1.0, None)
        self._views: List[Tuple[float, float]] = []    # when people were looked for, and which way

    # -- people ------------------------------------------------------------
    def _feet(self, cam: Camera, box: Box) -> Optional[np.ndarray]:
        left, top, right, bottom = box
        u = (left + right) / 2
        if bottom < cam.size[1] - 4:
            ray = cam.R.T @ np.array([*(np.array(cam.undistort(u, bottom)) - (cam.cx, cam.cy)), cam.f])
            if ray[2] > -1e-3:
                return None          # "feet" above the horizon: not standing on the floor
            return (cam.pos - ray * cam.pos[2] / ray[2])[:2]
        # Feet out of the picture: go by the head, or if that is cut off too, right here.
        ray = cam.R.T @ np.array([*(np.array(cam.undistort(u, top)) - (cam.cx, cam.cy)), cam.f])
        flat = ray[:2] / np.linalg.norm(ray[:2])
        reach = 0.7
        if top > 4 and ray[2] > 0:
            reach = min((self.c.person_height - cam.pos[2]) * np.linalg.norm(ray[:2]) / ray[2], 2.0)
        return cam.pos[:2] + reach * flat

    def see(self, t: float, cam: Camera, boxes: List[Box]) -> None:
        """People found in one frame (an empty list also says something)."""
        axis = cam.R[2]                                # the way the camera looks
        self._views = [q for q in self._views if t - q[0] < 1.0] + [(t, math.atan2(axis[1], axis[0]))]
        for box in boxes:
            p = self._feet(cam, box)
            if p is None:
                continue
            away = float(np.linalg.norm(p - cam.pos[:2]))
            r = float(np.clip((box[2] - box[0]) / 2 * away / cam.f, 0.3, 0.8))
            # A few pixels up or down are a long way at 8 m.
            gate = max(1.0, 0.3 * away)
            near = [q for q in self.people if np.linalg.norm(q.p + q.v * (t - q.t) - p) < gate and q.t < t]
            if near:
                q = min(near, key=lambda q: np.linalg.norm(q.p - p))
                dt = t - q.t
                guess = q.p + q.v * dt
                q.p, q.v, q.t = guess + 0.5 * (p - guess), q.v + 0.3 * (p - guess) / max(dt, 0.05), t
                q.r += 0.3 * (r - q.r)
                speed = np.linalg.norm(q.v)
                q.v *= min(1.0, 2.5 / max(speed, 1e-6))
            else:
                self.people.append(Person(p, np.zeros(2), t, r))
        # Should be in view and isn't: gone after 1 s. Out of view: remembered longer.
        self.people = [q for q in self.people
                       if t - q.t < (1.0 if cam.sees(np.array([*q.p, 0.9])) else self.c.remember_s)]

    # -- driving -----------------------------------------------------------
    def scene(self, t: float, body: Optional[float] = None) -> Scene:
        """For the axle, or for a part of the robot with radius `body`. People: now and in a second."""
        c = self.c
        size = c.robot_radius if body is None else body
        margin, person = (c.margin, c.person_margin) if body is None else (0.05, 0.3)
        out = [self.fixed + [0, 0, 0, 0, size + margin]]
        if body is None:
            out.append(self.area.lines(c.edge_m))
        for q in self.people:
            now = q.p + q.v * min(t - q.t, c.walk_s)
            out.append([[*now, *(now + q.v), q.r + size + person]])
        return Scene(self.area, np.vstack(out), self.fixed)

    def clear(self, a, b, t: float) -> bool:
        """Nothing between a and b, and b no further over the boundary than a wrong estimate explains."""
        S = self.scene(t)
        S.lines = S.lines[S.lines[:, 4] != self.c.edge_m]      # limit() watches the boundary
        near = np.linalg.norm(self.area.clip(b)[0] - b) < 0.6
        return bool(near and (S.leaving(a).gaps(a, b) >= 0).all())

    def way(self, t: float, pose: Pose, goal) -> Optional[np.ndarray]:
        """Where to drive now to end up at goal. None: it can't be reached at the moment."""
        goal, here = np.asarray(goal, float), np.array(pose[:2])
        if self._for[1] is None or t - self._for[0] > 0.1 or np.linalg.norm(goal - self._for[1]) > 0.02:
            self._route, self._for = self.scene(t).route(here, goal), (t, goal)
        r = self._route
        while r and len(r) > 1 and np.linalg.norm(r[0] - here) < 0.15:
            r.pop(0)
        return r[0] if r else None

    def limit(self, t: float, pose: Pose, v: float, pickup: bool = False) -> float:
        """Slow down in time for whatever is ahead. pickup: the ball is right in front."""
        if v <= 0:
            return -min(-v, self._backwards(t, pose))
        h = np.array([math.cos(pose[2]), math.sin(pose[2])])
        s = np.arange(0, 1.8, 0.05)
        axle = np.array(pose[:2]) + s[:, None] * h
        nose = axle + 0.2 * h        # the front half of the robot is a 0.3 m circle here
        g = self.scene(t, 0.3).gaps(nose, nose)
        edge = Scene(self.area, self.area.lines(self.c.edge_pickup_m if pickup else self.c.edge_m)
                     ).gaps(axle, axle)
        edge = np.where(self.area.inside(axle)[:, None], edge, -1.0)
        for gap in (g, edge):        # getting closer, not just being close
            bad = ((gap < 0) & (gap < gap[0] - 0.005)).any(1)
            if bad.any():
                room = max(s[np.argmax(bad)] - 0.05 - 0.1 * v, 0.0)
                v = min(v, math.sqrt(2 * self.cfg.robot.a_max * room))
        return min(v, self._careful(t, nose[0], h, pose[2]))

    def slow(self, t: float, pose: Pose, v: float) -> float:
        """v, or less if somebody is near. Doesn't look at the map."""
        h = np.array([math.cos(pose[2]), math.sin(pose[2])])
        return min(v, self._careful(t, np.array(pose[:2]) + 0.2 * h, h, pose[2]))

    def _backwards(self, t: float, pose: Pose) -> float:
        """Slowly, and not at all if somebody was last seen close behind or on their way there."""
        h = np.array([math.cos(pose[2]), math.sin(pose[2])])
        for q in self.people:
            to = _to_line(np.array(pose[:2]), q.p, q.p + q.v * min(t - q.t, self.c.walk_s)) - pose[:2]
            if to @ h < 0 and np.linalg.norm(to) < q.r + 0.4 + self.c.person_margin:
                return 0.0
        return self.c.back_mps

    def _careful(self, t: float, nose: np.ndarray, h: np.ndarray, heading: float) -> float:
        """
        Speed at which the robot can still stop before it meets anybody near its
        front, who may step this way at any moment. Slow too where nobody has
        looked yet: after a turn, a person there takes a few frames to be found.
        """
        c, a = self.c, self.cfg.robot.a_max
        v = math.inf
        for q in self.people:
            # Out of the picture they may have walked on, or stopped anywhere on the way.
            age = t - q.t
            to = _to_line(nose, q.p, q.p + q.v * min(age, c.walk_s)) - nose
            far = float(np.linalg.norm(to))
            if to @ h > -0.4 * far:
                room = max(far - q.r - 0.3 - c.doubt_m, 0.0)
                v = min(v, math.sqrt(c.step_mps ** 2 + 2 * a * room) - c.step_mps)
        looked = sum(abs(math.remainder(heading - way, 2 * math.pi)) < 0.6 for _, way in self._views)
        if looked < 3 and self._views:
            v = min(v, c.unseen_mps)
        return max(v, 0.2)
