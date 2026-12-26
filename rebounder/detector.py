"""
detector.py

Find the ball in frames from the robot's camera. Two detectors:

BallNet, the default: a small network trained on photos of real basketballs.
It is slow, so it searches the whole frame at half size until there is a
track, and after that only a full-size window around where the ball should be.

BallDetector, by colour: orange, round, and, while the robot is parked,
moving. Fast, but in photos of real games it misses about half the balls
(leather is often brown or striped) and finds many things that are not one.

Parked, the background stands still, so a moving orange blob is almost
certainly the ball. That is when a new shot is picked up. Once the robot
drives, everything in the picture moves and that test is useless; then the
shape has to be rounder and the tracker's gate (it knows where the ball should
be) throws out the rest.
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


class _Yolox:
    """YOLOX-Nano (Apache-2.0) in OpenCV."""

    def __init__(self, path: str, classes, min_score: float):
        self.net = cv2.dnn.readNetFromONNX(path)
        self.columns, self.min_score = [5 + c for c in classes], min_score

    def __call__(self, img: np.ndarray) -> np.ndarray:
        """(N, 4) centre x, y, width, height in pixels of img."""
        ih, iw = img.shape[:2]
        H, W = (-(-q // 32) * 32 for q in (ih, iw))
        img = cv2.copyMakeBorder(img, 0, H - ih, 0, W - iw, cv2.BORDER_CONSTANT, value=(114,) * 3)
        self.net.setInput(cv2.dnn.blobFromImage(img))
        raw = self.net.forward()[0]
        grid, stride = [], []
        for s in (8, 16, 32):
            y, x = np.mgrid[:H // s, :W // s]
            grid.append(np.column_stack([x.ravel(), y.ravel()]))
            stride.append(np.full(x.size, s))
        score = raw[:, 4] * raw[:, self.columns].max(1)
        k = score > self.min_score
        if not k.any():
            return np.zeros((0, 4))
        s = np.concatenate(stride)[k, None]
        centre = (raw[k, :2] + np.concatenate(grid)[k]) * s
        size = np.exp(raw[k, 2:4]) * s
        keep = cv2.dnn.NMSBoxes(np.hstack([centre - size / 2, size]).tolist(), score[k].tolist(),
                                self.min_score, 0.45)
        return np.hstack([centre, size])[np.ravel(keep)]


class BallNet:
    """Retrained for one class, basketballs. See docs/rebounder.md."""

    WINDOW = 416                     # px, multiple of 32

    def __init__(self, cfg: DetectorConfig):
        self.net = _Yolox(cfg.model, [0], cfg.min_score)

    def detect(self, bgr: np.ndarray, cam: Optional[Camera] = None,
               expect: Optional[Tuple[float, float, float]] = None,
               parked: bool = True) -> List[Detection]:
        """Same call as BallDetector.detect; `parked` makes no difference here."""
        h, w = bgr.shape[:2]
        if expect is None:
            scale, x0, y0 = 0.5, 0, 0
            img = cv2.resize(bgr, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
        else:
            u, v, r = expect
            # A ball filling the window is shrunk to a size the network knows.
            scale = min(1.0, 80.0 / max(r, 1.0))
            side = int(self.WINDOW / scale)
            x0 = int(np.clip(u - side / 2, 0, max(w - side, 0)))
            y0 = int(np.clip(v - side / 2, 0, max(h - side, 0)))
            img = bgr[y0:y0 + side, x0:x0 + side]
            if scale < 1:
                img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        out = []
        for cu, cv_, bw, bh in self.net(img) / scale:
            u, v = cu + x0, cv_ + y0
            if cam is not None:
                u, v = cam.undistort(u, v)
            # Blur and a wide lens stretch the ball one way only: the short side is its size.
            out.append(Detection(float(u), float(v), float(min(bw, bh)) / 2))
        return out


class ObstacleNet:
    """People, and things that get left on a court."""

    # COCO: person, bicycle, dog, backpack, suitcase, chair
    CLASSES = [0, 1, 16, 24, 28, 56]

    def __init__(self, cfg: DetectorConfig):
        self.net = _Yolox(cfg.obstacle_model, self.CLASSES, cfg.obstacle_score)

    def detect(self, bgr: np.ndarray, scale: float = 0.5) -> List[Tuple[float, float, float, float]]:
        """Left, top, right, bottom in raw pixels. scale: search a smaller copy, which is faster."""
        small = cv2.resize(bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale != 1 else bgr
        b = self.net(small) / scale
        h, w = bgr.shape[:2]
        lo, hi = b[:, :2] - b[:, 2:] / 2, b[:, :2] + b[:, 2:] / 2
        return [tuple(map(float, q)) for q in
                np.hstack([np.maximum(lo, 0), np.minimum(hi, (w, h))])]


def make_detector(cfg: DetectorConfig):
    return BallNet(cfg) if cfg.model else BallDetector(cfg)
