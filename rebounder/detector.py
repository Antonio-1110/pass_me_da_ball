"""
detector.py

Find the ball in frames from the robot's camera: orange, round, and, while
the robot is parked, moving.

Parked, the background stands still, so a moving orange blob is almost
certainly the ball. That is when a new shot is picked up. Once the robot
drives, everything in the picture moves and that test is useless; then the
shape has to be rounder and the tracker's gate (it knows where the ball should
be) throws out the rest.

Why not YOLO on the whole frame: with a 102 deg lens the ball is ~20 px wide
at 7 m in a 1536 px frame, and ~4 px once squeezed to the 320 px input the
player detector uses.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import cv2
import numpy as np

from .config import DetectorConfig
from .geometry import Camera
from .tracker import Detection


class BallDetector:
    def __init__(self, cfg: DetectorConfig):
        self.cfg = cfg
        self._bg: Optional[np.ndarray] = None      # running average, half size

    def detect(self, bgr: np.ndarray, cam: Optional[Camera] = None,
               expect: Optional[Tuple[float, float, float]] = None,
               parked: bool = True) -> List[Detection]:
        """
        parked: the camera has not moved since the last frame.
        expect: (u, v, r) in raw pixels where the tracker thinks the ball is.
        Returned detections are undistorted if a camera is given.
        """
        c = self.cfg
        moving = None
        if parked:
            # In colour: an orange ball can be exactly as bright as the wall behind it.
            small = cv2.resize(bgr, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
            if self._bg is None:
                self._bg = small.astype(np.float32)
            change = cv2.absdiff(small, cv2.convertScaleAbs(self._bg)).max(axis=2)
            moving = (change > c.motion_threshold).astype(np.uint8)
            cv2.accumulateWeighted(small, self._bg, 0.03)
            if expect is not None:
                u, v, r = expect
                cv2.circle(moving, (int(u / 2), int(v / 2)), int(2 * r) + 3, 1, -1)
            if not moving.any():
                return []
        else:
            self._bg = None

        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, np.array(c.hsv_low, np.uint8), np.array(c.hsv_high, np.uint8))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        # Cut the ball loose from thin orange things it touches (floor edge, lines, seats).
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,
                                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))

        out = []
        for contour in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]:
            # The highlight on top of the ball bites a piece out of the blob: use its hull.
            hull = cv2.convexHull(contour)
            if len(hull) < 5:
                continue
            (cu, cv_), (d1, d2), _ = cv2.fitEllipse(hull)
            minor, major = sorted((d1, d2))
            # A wide lens stretches the ball away from the centre, but never its short axis.
            r = minor / 2
            if r < c.min_radius_px or major > c.max_stretch * minor:
                continue
            fill = cv2.contourArea(contour) / (np.pi * minor * major / 4)
            if fill < (c.min_fill if parked else c.min_fill_driving):
                continue
            if moving is not None:
                x, y, w, h = (q // 2 for q in cv2.boundingRect(contour))
                if moving[y:y + h + 1, x:x + w + 1].mean() < c.min_moving:
                    continue
            u, v = cu, cv_
            if cam is not None:
                u, v = cam.undistort(u, v)
            out.append(Detection(float(u), float(v), float(r)))
        return out
