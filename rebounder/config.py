"""
config.py

Every tunable of the rebound tracker. Values marked ASSUMED have not been
measured on the real ball, court or robot: replace them when they have.

World frame (metres), same as the Blender animation: origin on the baseline
under the middle of the backboard, +x into the court, +y to the left when
looking from the baseline into the court, z up.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from passer.config import BallConfig, _merge

# FIBA 2026 equipment rules: ring top at 3.05 m, inside diameter 450-459 mm,
# inner edge 151 mm from a board face that is 1.2 m inside the baseline.
RIM = (1.577, 0.0, 3.05)


@dataclass
class DynamicsConfig:
    # A FIBA ball dropped from 1.8 m comes back to 1.035-1.085 m, so
    # e = sqrt(1.06 / 1.8). A soft ball or an outdoor court is lower.
    restitution: float = 0.77
    # Fraction of horizontal speed kept at the FIRST floor bounce. A hollow
    # ball that lands without spin and grips keeps 3/5; topspin keeps more,
    # backspin less. After that it spins at rolling speed and keeps it all.
    first_bounce_keep: float = 0.65
    settle_mps: float = 0.35         # rebounds slower than this become rolling
    roll_decel_mps2: float = 0.20    # besides air drag. ASSUMED: time a rolling ball on your court


@dataclass
class TrackerConfig:
    # 1-sigma ball centre error (px). The detector is good to 1-2 px; the rest
    # covers a camera pose that is a fraction of a degree off (0.3 deg = 3 px).
    pixel_noise: float = 5.0
    radius_noise_frac: float = 0.08  # 1-sigma apparent radius error, plus 1 px
    accel_noise: float = 2.0         # unmodelled acceleration: spin lift, drag error (m/s^2)
    roll_accel_noise: float = 0.5
    gate: float = 25.0               # squared Mahalanobis distance to accept a detection
    # Detections in a row outside the gate that mean "it hit something", not noise.
    hits_for_deflection: int = 3
    deflection_speed: float = 3.0    # velocity 1-sigma after hitting rim, board or player (m/s)
    min_updates: int = 8             # before the track is trusted
    lost_after_s: float = 0.7        # in view and still not found
    lost_hidden_s: float = 2.0       # where the camera can't see it, e.g. right in front of the robot
    still_s: float = 0.5             # in the air for this long without falling: not a free ball


@dataclass
class RobotConfig:
    """From the Dec 2026 robot design. The robot is not built, so all ASSUMED."""
    v_max: float = 2.0
    a_max: float = 1.5
    w_max: float = 3.0               # rad/s
    alpha_max: float = 6.0           # rad/s^2
    a_side: float = 2.0              # turning at speed: v * w stays below this, m/s^2
    mouth_m: float = 0.55            # axle to ball centre when the ball enters the funnel
    pocket_m: float = 0.39           # axle to ball centre once seated
    # The roller's underside is at 0.22 m, so a ball bouncing higher than
    # this (centre height) hits the roller instead of going under it.
    max_ball_z: float = 0.16
    max_closing_mps: float = 1.2     # ball speed relative to the pocket
    max_lateral_mps: float = 0.35    # sideways ball speed relative to the pocket
    margin_s: float = 0.15           # be there this early
    # Where it waits, facing the hoop (x, y).
    home: tuple = (3.2, 3.0)
    # Front camera: Camera Module 3 Wide on the mast, relative to the axle.
    camera_x: float = -0.03
    camera_z: float = 0.62
    camera_pitch_deg: float = 0.0    # + looks up


@dataclass
class WideConfig:
    """
    The fisheye for people, on the mast above the front camera. ASSUMED: an OV5647
    with a 220 degree lens at 1296 x 972, and its place. Calibrate your own.
    """
    use: bool = False
    x: float = -0.03                 # relative to the axle
    z: float = 0.70
    yaw_deg: float = 0.0             # + is left, + is up, + is clockwise as the camera sees it
    pitch_deg: float = 0.0
    roll_deg: float = 0.0
    size: tuple = (1296, 972)
    f: float = 337.5                 # px per radian from the middle of the lens
    cx: float = 648.0
    cy: float = 486.0
    dist: tuple = (0.0, 0.0, 0.0, 0.0)           # OpenCV's fisheye k1 to k4
    view_deg: float = 190.0          # how much of it to search for people
    up_deg: float = 45.0
    down_deg: float = 45.0


@dataclass
class PlannerConfig:
    horizon_s: float = 8.0
    dt: float = 0.04
    player_keepout_m: float = 0.6    # never collect a ball this close to the player
    creep_mps: float = 0.25          # up to a ball that lies against something
    unseen_s: float = 4.0            # after a shot is released: still no ball in sight, go looking


def _fiba_lines() -> list:
    half = [[0.0, 2.425, 5.8, 2.425], [0.0, -2.425, 5.8, -2.425], [5.775, -2.45, 5.775, 2.45],
            [0.0, 6.575, 2.99, 6.575], [0.0, -6.575, 2.99, -6.575], [0.025, -7.5, 0.025, 7.5]]
    return half + [[28 - x0, y0, 28 - x1, y1] for x0, y0, x1, y1 in half] + [
        [0.0, 7.475, 28.0, 7.475], [0.0, -7.475, 28.0, -7.475], [14.0, -7.5, 14.0, 7.5]]


@dataclass
class CourtConfig:
    """
    Painted lines the robot finds its position by, along their middle. Default:
    a FIBA court, 28 x 15 m. ASSUMED: measure yours. Both empty: don't use lines.
    """
    lines: list = field(default_factory=_fiba_lines)           # [x0, y0, x1, y1]
    # [centre x, centre y, radius, from, to]: degrees, 0 is along +x, + is to the left
    arcs: list = field(default_factory=lambda: [
        [1.575, 0.0, 6.725, -78.0, 78.0], [5.8, 0.0, 1.775, -90.0, 90.0], [14.0, 0.0, 1.775, 0.0, 360.0],
        [26.425, 0.0, 6.725, 102.0, 258.0], [22.2, 0.0, 1.775, 90.0, 270.0]])
    line_m: float = 0.05             # width of a line
    every: int = 3                   # frames
    min_contrast: float = 10.0       # line against the floor on both sides, of 255
    # How fast the odometry goes wrong, 1 sigma. ASSUMED.
    drift_per_m: float = 0.02        # metres per metre driven
    drift_turn: float = 0.01         # radians per radian turned
    drift_creep: float = 0.003       # radians per second


@dataclass
class NavConfig:
    # Easiest to set both of these on the map: python -m rebounder.area
    # Corners [x, y] of the area the robot may drive in, in order. The default
    # is 35 m to every side of the hoop, which is no real limit.
    boundary: list = field(default_factory=lambda: [
        [-35.0, -35.0], [35.0, -35.0], [35.0, 35.0], [-35.0, 35.0]])
    # Things that never move: [x, y, radius], or [x0, y0, x1, y1, radius] for a bench.
    # ASSUMED: the padded base of a roll-out hoop. Measure your own.
    fixed: list = field(default_factory=lambda: [
        [-1.95, -0.3, -1.95, 0.3, 0.45], [-2.5, -0.3, -2.5, 0.3, 0.45]])
    edge_m: float = 0.33             # axle to boundary; the nose sticks out about 0.15 m
    # Closer than that for the last metre to a ball, or one against a wall can't be had
    # once the odometry is off. The nose is then up to 0.4 m over the line.
    edge_pickup_m: float = 0.10
    robot_radius: float = 0.54       # axle to the front corners, so that it can always turn
    margin: float = 0.10
    person_margin: float = 0.40
    person_height: float = 1.7       # only used when their feet are out of the picture
    remember_s: float = 5.0          # people who are out of view
    step_mps: float = 1.4            # how fast someone close by may step in the way
    doubt_m: float = 0.25            # how wrong the camera may be about where they stand
    walk_s: float = 3.0              # people out of view are taken to walk on for this long
    unseen_mps: float = 0.5          # where no picture has been searched for people yet
    back_mps: float = 0.3            # backwards, where it can't see


@dataclass
class DockConfig:
    """
    Where the thrower takes the ball in. Seen by a robot that drives in: +ahead
    is into the thrower, +left is to the left. Sizes from the Dec 2026 design.
    Neither the thrower's intake nor the robot is built, so all ASSUMED.
    """
    at: Optional[list] = None        # [x, y, deg]: middle of the opening, and the way in. None: no thrower
    opening_m: float = 0.277         # half the width of the flared opening
    throat_m: float = 0.14           # half the width where the rollers take over ...
    funnel_m: float = 0.28           # ... this far in
    # What the robot must not drive into: [ahead, left, ahead, left, radius] lines.
    body: list = field(default_factory=lambda: [[0.35, 0.0, 0.85, 0.0, 0.25], [0.9, -0.38, 1.5, -0.38, 0.42]])
    margin_m: float = 0.08           # keep this much more clear: it may be put down a little off its place
    # AprilTags (36h11) that face a robot driving in: [id, ahead, left, height, size of the black square]
    tags: list = field(default_factory=lambda: [[0, 0.27, -0.30, 0.41, 0.16], [1, 0.27, 0.30, 0.41, 0.16]])
    # Letting go: with the axle this far in front of the opening, no faster than this.
    release_m: float = 1.1
    stop_m: float = 0.75
    drop_mps: float = 0.8
    aim_m: float = 0.08              # the ball would cross the opening this close to its middle
    eject_mps: float = 0.9           # how fast the roller pushes the ball out
    eject_s: float = 0.4
    patience_s: float = 2.0           # somebody in front of the opening: after this, look for a way around them

    def world(self, ahead: float, left: float) -> tuple:
        x, y, deg = self.at
        c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
        return x + ahead * c - left * s, y + ahead * s + left * c

    def fixed(self, margin: float = 0.0) -> list:
        """The thrower as obstacles, in court coordinates."""
        return [[*self.world(a, b), *self.world(c, d), r + margin] for a, b, c, d, r in self.body] if self.at else []

    def corners(self) -> dict:
        """Tag id -> its corners in court coordinates: top left, then clockwise as seen by the camera."""
        return {int(k): [(*self.world(a, b + q * s / 2), z + p * s / 2) for q, p in ((1, 1), (-1, 1), (-1, -1), (1, -1))]
                for k, a, b, z, s in self.tags} if self.at else {}


@dataclass
class DetectorConfig:
    # Trained network, OpenCV runs it. Empty: colour only.
    model: str = str(Path(__file__).with_name("ball_nano.onnx"))
    min_score: float = 0.3
    # The same network as published, for people and things in the way. Empty: don't look.
    obstacle_model: str = str(Path(__file__).with_name("coco_nano.onnx"))
    obstacle_score: float = 0.35
    obstacle_every: int = 5          # frames; it costs as much as finding the ball
    # -- colour detector --
    # OpenCV HSV, hue 0-179. ASSUMED: tune on your ball and your lights.
    hsv_low: tuple = (1, 80, 60)
    hsv_high: tuple = (11, 255, 255)
    motion_threshold: int = 18       # change in any colour channel that counts as moving
    min_moving: float = 0.4          # share of the blob's box that has to be moving
    min_radius_px: float = 5.0
    min_fill: float = 0.6            # blob area / fitted ellipse area, robot parked
    max_stretch: float = 1.8         # long / short axis; about 1.5 in the corners of a 102 deg lens
    min_fill_driving: float = 0.75   # stricter: there is no motion test then


@dataclass
class Config:
    ball: BallConfig = field(default_factory=BallConfig)
    dynamics: DynamicsConfig = field(default_factory=DynamicsConfig)
    tracker: TrackerConfig = field(default_factory=TrackerConfig)
    robot: RobotConfig = field(default_factory=RobotConfig)
    wide: WideConfig = field(default_factory=WideConfig)
    planner: PlannerConfig = field(default_factory=PlannerConfig)
    nav: NavConfig = field(default_factory=NavConfig)
    detector: DetectorConfig = field(default_factory=DetectorConfig)
    court: CourtConfig = field(default_factory=CourtConfig)
    dock: DockConfig = field(default_factory=DockConfig)


def load_config(*paths: Optional[str]) -> Config:
    """Defaults, then each file on top of the one before."""
    cfg = Config()
    for path in filter(None, paths):
        import yaml
        with open(path, encoding="utf-8") as f:
            _merge(cfg, yaml.safe_load(f) or {})
    return cfg
