"""
geometry.py

A calibrated camera: where it is, which way it looks, and how world points
map to pixels. Pixels are undistorted once, at detection time, so the tracker
only ever sees a plain pinhole camera.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import Sequence, Tuple

import cv2
import numpy as np

from .config import RobotConfig


@dataclass
class Camera:
    f: float                         # focal length (px)
    cx: float
    cy: float
    R: np.ndarray                    # world -> camera (x right, y down, z forward)
    pos: np.ndarray                  # camera centre in the world
    size: Tuple[int, int] = (1536, 864)
    dist: Sequence[float] = field(default_factory=lambda: (0.0, 0.0, 0.0, 0.0))

    @classmethod
    def looking_at(cls, pos, target, hfov_deg: float = 102.0, size=(1536, 864)) -> "Camera":
        pos, target = np.asarray(pos, float), np.asarray(target, float)
        z = (target - pos) / np.linalg.norm(target - pos)
        x = np.cross(z, [0.0, 0.0, 1.0])
        x /= np.linalg.norm(x)
        R = np.array([x, np.cross(z, x), z])
        f = size[0] / 2 / math.tan(math.radians(hfov_deg / 2))
        return cls(f, size[0] / 2, size[1] / 2, R, pos, size)

    @classmethod
    def on_robot(cls, rc: RobotConfig, size=(1536, 864)) -> "Camera":
        """The front camera as designed, in the ROBOT frame (x forward, y left, axle origin)."""
        p = math.radians(rc.camera_pitch_deg)
        pos = np.array([rc.camera_x, 0.0, rc.camera_z])
        return cls.looking_at(pos, pos + [math.cos(p), 0.0, math.sin(p)], size=size)

    def at(self, pose) -> "Camera":
        """This robot-frame camera in the world, with the robot at pose (x, y, heading)."""
        x, y, th = pose
        c, s = math.cos(th), math.sin(th)
        W = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
        return replace(self, R=self.R @ W.T, pos=W @ self.pos + [x, y, 0.0])

    @property
    def K(self) -> np.ndarray:
        return np.array([[self.f, 0, self.cx], [0, self.f, self.cy], [0, 0, 1.0]])

    def project(self, P: np.ndarray, radius: float) -> np.ndarray:
        """(N, 3) world points -> (N, 3) of u, v, apparent ball radius (px)."""
        c = (np.atleast_2d(P) - self.pos) @ self.R.T
        z = np.maximum(c[:, 2], 0.05)
        return np.column_stack([self.cx + self.f * c[:, 0] / z,
                                self.cy + self.f * c[:, 1] / z,
                                self.f * radius / z])

    def sees(self, p: np.ndarray) -> bool:
        if (self.R @ (np.asarray(p) - self.pos))[2] < 0.2:
            return False
        u, v, _ = self.project(p, 0.0)[0]
        return 0 <= u < self.size[0] and 0 <= v < self.size[1]

    def locate(self, u: float, v: float, r_px: float, radius: float) -> np.ndarray:
        """Rough world position of a ball from ONE detection, using its size."""
        z = self.f * radius / r_px
        return self.pos + self.R.T @ np.array(
            [(u - self.cx) * z / self.f, (v - self.cy) * z / self.f, z])

    def undistort(self, u: float, v: float) -> Tuple[float, float]:
        if not any(self.dist):
            return u, v
        p = cv2.undistortPoints(np.array([[[u, v]]], float), self.K,
                                np.asarray(self.dist, float), P=self.K)
        return float(p[0, 0, 0]), float(p[0, 0, 1])

    # -- calibration -------------------------------------------------------
    @classmethod
    def from_landmarks(cls, world, pixels, hfov_deg: float, size,
                       dist=(0.0, 0.0, 0.0, 0.0)) -> "Camera":
        """Pose from 6 or more known court points (rim, board corners, line corners)."""
        cam = cls.looking_at((0, 0, 0), (1, 0, 0), hfov_deg, tuple(size))
        world, pixels = np.asarray(world, float), np.asarray(pixels, float)
        if len(world) < 6:
            raise ValueError("need at least 6 landmarks")
        ok, rvec, tvec = cv2.solvePnP(world, pixels, cam.K, np.asarray(dist, float),
                                      flags=cv2.SOLVEPNP_SQPNP)
        if not ok:
            raise ValueError("could not solve the camera pose; check the landmarks")
        rvec, tvec = cv2.solvePnPRefineLM(world, pixels, cam.K, np.asarray(dist, float),
                                          rvec, tvec)
        cam.R = cv2.Rodrigues(rvec)[0]
        cam.pos = -cam.R.T @ tvec.ravel()
        cam.dist = tuple(dist)
        return cam

    def reprojection_error(self, world, pixels) -> np.ndarray:
        """Pixel error of each landmark."""
        rvec = cv2.Rodrigues(self.R)[0]
        p, _ = cv2.projectPoints(np.asarray(world, float), rvec, -self.R @ self.pos,
                                 self.K, np.asarray(self.dist, float))
        return np.linalg.norm(p[:, 0] - np.asarray(pixels, float), axis=1)
