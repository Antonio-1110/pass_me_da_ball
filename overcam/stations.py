"""
stations.py

The fixed places where the camera hangs: several for each half of the court, one
at half court. Each is six numbers: x, y, z of the camera and of the point it looks at.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np

from .config import Config
from .rig import Rig
from .view import direction

Key = Tuple[int, int]                    # half (1: right, -1: left, 0: half court) and which one of it
HALVES = {1: "right", -1: "left", 0: "half court"}


@dataclass
class Station:
    name: str                            # "right 1", "left 3", "half court"
    eye: np.ndarray
    look: np.ndarray                     # pan and tilt


def six(place) -> bool:
    return (isinstance(place, (list, tuple)) and len(place) == 6
            and all(isinstance(q, (int, float)) and math.isfinite(q) for q in place))


def mirror(place, length: float) -> tuple:
    x, y, z, ax, ay, az = place
    return (length - x, y, z, length - ax, ay, az)


def places(cfg: Config) -> Dict[int, list]:
    """The six numbers of every station, by half."""
    c = cfg.director
    left = c.left or [mirror(p, cfg.court.length) for p in c.right if six(p)]
    return {1: list(c.right), -1: list(left), 0: [c.half_court]}


def stations(cfg: Config, rig: Rig) -> Dict[Key, Station]:
    """All stations, checked. ValueError names the one that can't be."""
    g, out = cfg.gimbal, {}
    for half, those in places(cfg).items():
        if not those:
            raise ValueError(f"director.{HALVES[half]} needs at least one station")
        for i, place in enumerate(those):
            name = HALVES[half] + (f" {i + 1}" if half else "")
            if not six(place):
                raise ValueError(f"station {name}: six numbers, x y z of the camera and of the point it looks at")
            eye, aim = np.array(place[:3], float), np.array(place[3:], float)
            if not np.allclose(eye, rig.clip(eye)):
                raise ValueError(f"station {name} is outside the box the camera may fly in")
            pan, up, _ = direction(eye, aim)
            if abs(pan) > g.max_pan or not g.min_tilt <= -up <= g.max_tilt:
                raise ValueError(f"station {name}: the gimbal can't look there (pan {pan:.0f}, tilt {-up:.0f})")
            out[half, i] = Station(name, eye, np.array([pan, -up]))
    return out
