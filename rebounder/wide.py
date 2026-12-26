"""
wide.py

The second camera: a fisheye that looks ahead and to both sides, for people only.
The ball keeps using the front camera, which shows it larger.

The network was trained on ordinary pictures, where people stand upright. So the
fisheye picture is first unrolled onto a cylinder: 190 degrees next to each other,
and everything that stands up stays straight. Navigator gets the people from there
as if two ordinary cameras had seen them, one turned to each side.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Tuple

import cv2
import numpy as np

from .config import WideConfig
from .geometry import Camera

Box = Tuple[float, float, float, float]


@dataclass
class WideCamera:
    c: WideConfig
    sides: List[Camera] = field(init=False)      # what it amounts to, in the robot frame

    def __post_init__(self):
        c = self.c
        self.f = c.f                             # px per radian in the middle: keep the lens's detail
        self.half = math.radians(c.view_deg / 2)
        self.top = math.tan(math.radians(c.up_deg))
        self.size = int(2 * self.half * self.f), int((self.top + math.tan(math.radians(c.down_deg))) * self.f)
        w, h = self.size
        # Where each pixel of the unrolled picture is in the fisheye picture.
        a = (w / 2 - np.arange(w) - 0.5) / self.f                      # + is left
        z = self.top - (np.arange(h) + 0.5) / self.f
        a, z = np.meshgrid(a, z)
        ray = np.stack([np.cos(a), np.sin(a), z], -1)                  # robot frame: ahead, left, up
        yaw, pitch, roll = np.radians([c.yaw_deg, c.pitch_deg, c.roll_deg])
        ahead = np.array([math.cos(yaw) * math.cos(pitch), math.sin(yaw) * math.cos(pitch), math.sin(pitch)])
        right = np.array([math.sin(yaw), -math.cos(yaw), 0.0])
        down = np.cross(ahead, right)
        right, down = (math.cos(roll) * right + math.sin(roll) * down, math.cos(roll) * down - math.sin(roll) * right)
        x, y, fwd = ray @ right, ray @ down, ray @ ahead
        off = np.arctan2(np.hypot(x, y), fwd)                          # angle from the lens's axis
        k1, k2, k3, k4 = c.dist
        r = c.f * off * (1 + off ** 2 * (k1 + off ** 2 * (k2 + off ** 2 * (k3 + off ** 2 * k4))))
        r = r / np.maximum(np.hypot(x, y), 1e-9)
        self.maps = cv2.convertMaps((c.cx + r * x).astype(np.float32), (c.cy + r * y).astype(np.float32), cv2.CV_16SC2)
        side = self.half / 2
        tall = int(2 * max(self.top, math.tan(math.radians(c.down_deg))) / math.cos(side) * self.f)
        pos = np.array([c.x, 0.0, c.z])
        self.sides = [Camera.looking_at(pos, pos + [math.cos(b), math.sin(b), 0.0], math.degrees(2 * side),
                                        (int(2 * math.tan(side) * self.f), tall)) for b in (side, -side)]

    def unroll(self, frame: np.ndarray) -> np.ndarray:
        return cv2.remap(frame, *self.maps, cv2.INTER_LINEAR)

    def split(self, boxes: List[Box]) -> List[Tuple[Camera, List[Box]]]:
        """Boxes in the unrolled picture -> for each side its camera and the same boxes in its picture."""
        out = [(cam, []) for cam in self.sides]
        w, h = self.size
        for left, top, right, bottom in boxes:
            a = (w / 2 - (left + right) / 2) / self.f
            cam, found = out[0 if a > 0 else 1]
            off = (self.half / 2 if a > 0 else -self.half / 2) - a     # + is to the right of that camera's middle
            u = cam.cx + cam.f * math.tan(off)
            half = cam.f * math.tan(min((right - left) / 2 / self.f, 1.0))
            stretch = cam.f / self.f / math.cos(off)
            head, feet = (cam.cy + (v - self.top * self.f) * stretch for v in (top, bottom))
            found.append((u - half, 0.0 if top < 4 else head, u + half, cam.size[1] if bottom > h - 4 else feet))
        return out
