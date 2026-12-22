"""
detector.py

Find the ball in a frame from a FIXED camera: orange, round, and moving.

Why not YOLO here: with a 102 deg lens the ball is only ~20 px wide at 7 m in
a 1536 px frame, and ~4 px once that is squeezed to the 320 px YOLO input the
player detector uses. Colour and motion work at full resolution and are cheap.
A ball that has stopped moving fades into the background, so near the place
the tracker expects it, colour alone is enough.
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
        self._bg: Optional[np.ndarray] = None

    def detect(self, bgr: np.ndarray, cam: Optional[Camera] = None,
               expect: Optional[Tuple[float, float, float]] = None) -> List[Detection]:
        """
        expect: (u, v, r) in raw pixels where the tracker thinks the ball is.
        Returned detections are undistorted if a camera is given.
        """
        c = self.cfg
        grey = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        if self._bg is None:
            self._bg = grey.astype(np.float32)
        moving = cv2.absdiff(grey, cv2.convertScaleAbs(self._bg)) > c.motion_threshold
        cv2.accumulateWeighted(grey, self._bg, 0.03)
        moving = cv2.dilate(moving.astype(np.uint8), np.ones((5, 5), np.uint8))
        if expect is not None:
            u, v, r = expect
            cv2.circle(moving, (int(u), int(v)), int(4 * r) + 5, 1, -1)

        # HSV only where something moves: most of the frame is skipped.
        x, y, w, h = cv2.boundingRect(moving)
        if w == 0:
            return []
        hsv = cv2.cvtColor(bgr[y:y + h, x:x + w], cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, np.array(c.hsv_low, np.uint8), np.array(c.hsv_high, np.uint8))
        mask &= moving[y:y + h, x:x + w] * 255
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))

        out = []
        for contour in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]:
            (cu, cv_), r = cv2.minEnclosingCircle(contour)
            if r < c.min_radius_px:
                continue
            if cv2.contourArea(contour) / (np.pi * r * r) < c.min_fill:
                continue
            u, v = cu + x, cv_ + y
            if cam is not None:
                u, v = cam.undistort(u, v)
            out.append(Detection(float(u), float(v), float(r)))
        return out
