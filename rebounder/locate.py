"""
locate.py

Correct the odometry with the court lines the camera sees.

The odometry is never far off, so there is no need to recognise the court. Each
line on the map is looked for close to where it should appear: at points along
it, sideways, for a stripe of the right width that differs from the floor on
both sides. The pose that fits the offsets best, weighed against how far the
odometry can have drifted since the last time, becomes the new pose. One
straight line only corrects the position across it; the rest stays as it was.

A camera tilted by 0.3 degrees more than thought puts a line 8 m away half a
metre wrong, so the tilt is worked out at the same time.
"""

from __future__ import annotations

import math
from dataclasses import replace
from typing import Optional

import cv2
import numpy as np

from .config import Config
from .geometry import Camera
from .odometry import Odometry


class Locator:
    SPACING = 0.15                   # between points on a line (m)
    MAX_POINTS = 400
    MIN_POINTS = 12
    TAG_PX = 1.0                     # error of a tag's corner in the picture, 1 sigma
    # Errors all points share: how the camera sits on the robot, how well the lines were measured.
    SHARED = np.diag([0.03, 0.03, 0.004, 0.001, 0.001]) ** 2

    def __init__(self, cfg: Config):
        c = self.c = cfg.court
        P, N = [np.zeros((0, 2))], [np.zeros((0, 2))]
        for x0, y0, x1, y1 in c.lines:
            a, d = np.array([x0, y0]), np.array([x1 - x0, y1 - y0])
            n = max(int(np.linalg.norm(d) / self.SPACING), 1)
            P.append(a + (np.arange(n) + 0.5)[:, None] / n * d)
            N.append(np.tile([-d[1], d[0]] / np.linalg.norm(d), (n, 1)))
        for x, y, r, lo, hi in c.arcs:
            n = max(int(r * math.radians(hi - lo) / self.SPACING), 1)
            a = np.radians(lo + (np.arange(n) + 0.5) / n * (hi - lo))
            N.append(np.column_stack([np.cos(a), np.sin(a)]))
            P.append([x, y] + r * N[-1])
        self.points, self.normals = np.vstack(P), np.vstack(N)
        self.tilt = np.zeros(2)      # of the camera, about the robot's forward and left axes (rad)
        # How wrong x, y, heading and tilt may be.
        self.P = np.diag([0.05, 0.05, 0.02, 0.006, 0.006]) ** 2
        self._last: Optional[tuple] = None
        self.tags = {k: np.array(v) for k, v in cfg.dock.corners().items()}
        self.lost = False            # True: the pose is a guess, take it from the first tag in view
        self._odd = 0                # tags in a row that don't fit the pose
        self._finder = None

    def _drift(self, t: float, travelled: float, yaw: float, heading: float) -> None:
        """Add what the odometry may have gone wrong by since the last call."""
        if self._last is not None:
            t0, s0, yaw0 = self._last
            ds, turn = travelled - s0, abs(yaw - yaw0)
            F = np.eye(5)            # a heading error moves everything driven after it sideways
            F[:2, 2] = -ds * math.sin(heading), ds * math.cos(heading)
            c = self.c
            self.P = F @ self.P @ F.T + np.diag([
                *[(c.drift_per_m * ds) ** 2] * 2,
                (c.drift_turn * turn) ** 2 + (c.drift_creep * (t - t0)) ** 2,
                *[0.003 ** 2] * 2])  # shaking
        self._last = (t, travelled, yaw)

    def camera(self, mount: Camera, tilt=None) -> Camera:
        """The mount with the tilt found so far."""
        rx, ry = self.tilt if tilt is None else tilt
        return replace(mount, R=mount.R @ cv2.Rodrigues(np.array([rx, ry, 0.0]))[0].T)

    def correct(self, t: float, frame: np.ndarray, mount: Camera, odo: Odometry) -> bool:
        """frame: captured at time t. True if lines or a tag were found and odo was corrected."""
        tagged = bool(self.tags) and self.see_tags(t, self.find_tags(frame), mount, odo)
        return self._lines(t, frame, mount, odo) or tagged

    # -- tags --------------------------------------------------------------
    def find_tags(self, frame: np.ndarray) -> list:
        """[(id, 4 x 2 pixels)] for the tags on the map."""
        if self._finder is None:
            p = cv2.aruco.DetectorParameters()
            p.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
            self._finder = cv2.aruco.ArucoDetector(
                cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11), p)
        corners, ids, _ = self._finder.detectMarkers(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
        return [] if ids is None else [(int(i), c[0]) for i, c in zip(ids.ravel(), corners) if int(i) in self.tags]

    def see_tags(self, t: float, found: list, mount: Camera, odo: Odometry) -> bool:
        """Tags found in the frame captured at time t. True if odo was corrected."""
        if not found:
            return False
        world = np.vstack([self.tags[i] for i, _ in found])
        px = np.array([mount.undistort(u, v) for _, c in found for u, v in c])
        pose = np.array([*odo.at(t), *self.tilt])
        self._drift(t, *odo.raw_at(t), pose[2])
        if not self.lost:
            new, P = self._fit_tags(world, px, mount, pose, self.P)
            d = new - pose
            if d @ np.linalg.solve(self.P + self.SHARED, d) < 16:
                self.P, self.tilt, self._odd = P, new[3:], 0
                odo.move(t, tuple(new[:3]))
                return True
            self._odd += 1           # it can't be there. Carried away, if this goes on
            if self._odd < 5:
                return False
        # A small flat thing seen from afar fits two ways, mirrored. Only move if one is clearly better.
        wide, fits = np.diag([0.5, 0.5, 0.2, 0.006, 0.006]) ** 2, []
        for start in self._from_nothing(world, px, mount):
            g, P = self._fit_tags(world, px, mount, np.array([*start, 0.0, 0.0]), wide)
            off = (self._project(world, mount, g) - px.ravel()) / self.TAG_PX
            fits.append((off @ off + g[3:] @ g[3:] / 0.006 ** 2, g, P))
        fits.sort(key=lambda f: f[0])
        if not fits or fits[0][0] > 4 * len(px) or \
                any(f[0] < fits[0][0] + 12 and np.linalg.norm(f[1][:2] - fits[0][1][:2]) > 0.2 for f in fits[1:]):
            return False
        _, new, self.P = fits[0]
        self.tilt, self._odd, self.lost = new[3:], 0, False
        odo.move(t, tuple(new[:3]))
        return True

    def _project(self, world, mount: Camera, g):
        return self.camera(mount, g[3:]).at(g[:3]).project(world, 0.0)[:, :2].ravel()

    def _fit_tags(self, world, px, mount: Camera, prior, P):
        info, g = np.linalg.inv(P), prior
        for _ in range(4):
            at = self._project(world, mount, g)
            J = np.column_stack([(self._project(world, mount, g + e) - at) / 1e-5 for e in 1e-5 * np.eye(5)])
            A = J.T @ J / self.TAG_PX ** 2
            g = g + np.linalg.solve(A + info, J.T @ (px.ravel() - at) / self.TAG_PX ** 2 + info @ (prior - g))
        return g, np.linalg.inv(A + info) + self.SHARED

    @staticmethod
    def _from_nothing(world, px, mount: Camera) -> list:
        """The poses that fit the tags alone, with the robot standing on its wheels."""
        ok, rot, move, _ = cv2.solvePnPGeneric(world, px[:, None], mount.K, None, flags=cv2.SOLVEPNP_IPPE)
        out = []
        for r, m in zip(rot, move) if ok else ():
            R = cv2.Rodrigues(r)[0]
            body = R.T @ mount.R         # robot axes in the world
            if body[2, 2] > 0.9:
                at = (-R.T @ m).ravel() - body @ mount.pos
                out.append((at[0], at[1], math.atan2(body[1, 0], body[0, 0])))
        return out

    # -- lines -------------------------------------------------------------
    def _lines(self, t: float, frame: np.ndarray, mount: Camera, odo: Odometry) -> bool:
        if self.lost or not len(self.points):       # lines look alike: they can't say where from nothing
            return False
        pose = np.array([*odo.at(t), *self.tilt])
        self._drift(t, *odo.raw_at(t), pose[2])
        new = pose
        for sigmas in (3.0, 1.0, 0.5):      # again from the better pose, looking less far
            fit = self._fit(frame, mount, new, pose, sigmas)
            if fit is None:
                return False
            new, P = fit
        d = new - pose
        if d @ np.linalg.solve(self.P + self.SHARED, d) > 16:     # further off than it can be
            return False
        self.P, self.tilt = P, new[3:]
        odo.move(t, tuple(new[:3]))
        return True

    def _fit(self, frame, mount: Camera, guess, prior, sigmas: float):
        seen = self._offsets(frame, self.camera(mount, guess[3:]).at(guess[:3]), guess, sigmas)
        if seen is None:
            return None
        J, off, sigma = seen
        info = np.linalg.inv(self.P)
        x = np.zeros(5)
        back = prior - guess
        w = np.ones(len(off))
        for _ in range(8):           # points on something else lose their say
            A = (J * (w / sigma ** 2)[:, None]).T @ J
            x = np.linalg.solve(A + info, (J * (w / sigma ** 2)[:, None]).T @ -off + info @ back)
            e = (J @ x + off) / sigma
            w = 1 / (1 + (e / 2) ** 2) ** 2
        if (w > 0.25).sum() < max(self.MIN_POINTS, 0.6 * len(w)):
            return None
        return guess + x, np.linalg.inv(A + info) + self.SHARED

    @staticmethod
    def _shift(p, n, cam: Camera, pose):
        """How far a point seen at p moves along n, per unit of x, y, heading and tilt."""
        rel = p - pose[:2]
        ray = np.column_stack([p, np.zeros(len(p))]) - cam.pos
        out = [n[:, 0], n[:, 1], n[:, 1] * rel[:, 0] - n[:, 0] * rel[:, 1]]
        c, s = math.cos(pose[2]), math.sin(pose[2])
        for axis in ([c, s, 0.0], [-s, c, 0.0]):
            d = np.cross(axis, ray)              # the ray turns and meets the floor elsewhere
            d = d[:, :2] + ray[:, :2] * (d[:, 2] / cam.pos[2])[:, None]
            out.append(np.sum(d * n, axis=1))
        return np.column_stack(out)

    def _offsets(self, frame, cam: Camera, pose, sigmas: float):
        """Where each line in view really is, sideways from where it should be (m)."""
        c = self.c
        q = np.column_stack([self.points, np.zeros(len(self.points))])
        depth = (q - cam.pos) @ cam.R[2]
        uv = cam.project(q, 0.0)[:, :2]
        w, h = cam.size
        # width of the line in the picture
        half = np.column_stack([self.normals, np.zeros(len(q))]) * c.line_m / 2
        wide = np.linalg.norm(cam.project(q + half, 0.0)[:, :2] - cam.project(q - half, 0.0)[:, :2], axis=1)
        k = np.flatnonzero((depth > 0.5) & (wide > 1.5) & (uv[:, 0] > 0) & (uv[:, 0] < w)
                           & (uv[:, 1] > 0) & (uv[:, 1] < h))
        if len(k) < self.MIN_POINTS:
            return None
        k = k[:: len(k) // self.MAX_POINTS + 1]
        p, n, wide = self.points[k], self.normals[k], wide[k]
        J = self._shift(p, n, cam, pose)
        reach = np.clip(sigmas * np.sqrt(np.einsum("ij,jk,ik->i", J, self.P, J)), 0.10, 0.60)

        step = c.line_m / 5
        s = np.arange(-round(0.75 / step), round(0.75 / step) + 1) * step
        G = p[:, None] + s[None, :, None] * n[:, None]
        U = cam.project(np.column_stack([G.reshape(-1, 2), np.zeros(G.shape[0] * G.shape[1])]), 0.0)[:, :2]
        if any(cam.dist):
            x = np.column_stack([(U - [cam.cx, cam.cy]) / cam.f, np.ones(len(U))])
            U = cv2.projectPoints(x, np.zeros(3), np.zeros(3), cam.K, np.asarray(cam.dist, float))[0][:, 0]
        U = U.reshape(*G.shape).astype(np.float32)
        img = cv2.remap(frame, U[..., 0], U[..., 1], cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
        inside = (U[..., 0] >= 0) & (U[..., 0] < w) & (U[..., 1] >= 0) & (U[..., 1] < h)

        # Stripe filter: 5 samples of line against 5 on either side, one sample apart.
        mean = cv2.blur(img, (5, 1), borderType=cv2.BORDER_REPLICATE)
        left, right = np.roll(mean, 6, axis=1), np.roll(mean, -6, axis=1)
        up = np.minimum(mean - left, mean - right)
        down = np.minimum(left - mean, right - mean)
        score = np.maximum(up, down).max(axis=2)
        ok = inside & np.roll(inside, 6, axis=1) & np.roll(inside, -6, axis=1) & (np.abs(s) <= reach[:, None])
        noise = np.sqrt((np.maximum(score, 0) ** 2).mean(axis=1))
        score = np.where(ok, score, -1.0)
        i = score.argmax(axis=1)
        if sigmas < 1:               # by now lines that are there should be found
            found = score[np.arange(len(i)), i] > c.min_contrast
            if found.mean() < 0.3:
                return None
        good = score[np.arange(len(i)), i] > np.maximum(c.min_contrast, 2.0 * noise)
        if good.sum() < self.MIN_POINTS:
            return None
        # A pixel of error, on the ground, plus a camera tilted by a fraction of a degree.
        sigma = 1.5 * c.line_m / wide + 0.02
        sigma *= math.sqrt(max(good.sum() / 25, 1.0))      # neighbours are not independent
        return J[good], s[i[good]], sigma[good]
