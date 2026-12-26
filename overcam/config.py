"""
config.py

Every tunable of the overhead camera. Metres, seconds, degrees, newtons.
The court lies with one corner at 0, 0: x along it, y from the camera's side to
the far side, z up. Pan 0 looks straight across the court (+y), + is to the
right (+x). Tilt is how far the camera looks down.
Values marked ASSUMED depend on a gym, winches and a gimbal that are not chosen yet.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from passer.config import _merge
from rebounder.config import DetectorConfig
from streamcam.config import TrackConfig


@dataclass
class CourtConfig:
    length: float = 28.0
    width: float = 15.0
    margin: float = 0.7              # people further out than this are not playing


@dataclass
class ViewConfig:
    size: tuple = (1920, 1080)
    hfov_deg: float = 84.0           # ASSUMED: measure your lens (streaming resolution, stabilisation off)
    delay_s: float = 0.05            # ASSUMED: from the light to the picture arriving here


@dataclass
class RigConfig:
    # ASSUMED: the four pulleys, where the cables leave for the camera
    anchors: tuple = ((-2.5, -4.3, 8.5), (30.5, -4.3, 8.5), (30.5, 16.8, 8.5), (-2.5, 16.8, 8.5))
    mass_kg: float = 5.0             # ASSUMED: camera, gimbal, battery and frame
    stiffness_n: float = 200e3       # ASSUMED: pull that would stretch a cable to twice its length (3 mm Dyneema)
    min_tension: float = 15.0        # a slack cable jumps off its drum
    max_tension: float = 400.0       # ASSUMED: what winch and pulleys may carry
    preload: float = 120.0           # pull shared by all cables on top of the weight: more is stiffer
    max_line_speed: float = 4.0      # ASSUMED
    # The camera never leaves this box. The bottom stays clear of the backboards (3.95 m) and of high shots.
    low: tuple = (5.0, -2.1, 5.5)
    high: tuple = (23.0, 13.0, 7.2)
    max_speed: float = 3.5
    max_accel: float = 1.6
    ease_s: float = 0.35             # rounds off starts and stops, so that the camera doesn't swing
    gain: float = 1.2                # speed for every metre from the goal
    hold_gain: float = 2.5           # pulls the camera back to its planned path, 1/s
    tension_gain: float = 2.5e-4     # a cable gives way this much for every newton too much, m/s
    max_off_m: float = 0.6           # this far from the planned path: something is wrong, stop


@dataclass
class GimbalConfig:
    max_speed_dps: float = 90.0      # ASSUMED
    max_accel_dps2: float = 300.0    # ASSUMED
    min_tilt: float = 0.0
    max_tilt: float = 80.0
    max_pan: float = 130.0
    gain: float = 5.0


@dataclass
class DirectorConfig:
    # The camera has three stations: one for each half of the court and one at half court. It hangs at one of them or
    # flies to another, always the same way. "above": over the near side of the court, behind the attack, looking to
    # the basket.
    # "side": next to the court, looking across it.
    style: str = "above"
    # The station of the right half and the point it looks at. The one of the left half is its mirror image.
    above_eye: tuple = (10.0, 2.0, 6.8)
    above_aim: tuple = (18.5, 7.5, 1.0)
    above_mid_eye: tuple = (14.0, 2.0, 6.8)  # half court: on the way, and to find play again
    above_mid_aim: tuple = (14.0, 8.0, 1.0)
    side_eye: tuple = (16.0, -2.0, 6.8)
    side_aim: tuple = (20.0, 5.0, 1.0)
    side_mid_eye: tuple = (14.0, -2.0, 6.8)
    side_mid_aim: tuple = (14.0, 5.0, 1.0)
    turn_speed: float = 60.0         # at most, during a flight: deg/s and deg/s2
    turn_accel: float = 240.0
    gain: float = 2.0                # how sharply it brakes for a station
    ease_s: float = 0.35             # rounds off starts and stops
    there: float = 0.02              # this close to a station (1: from there to half court) it has arrived
    # Go to the other half once play moves that way and, going on for ahead_s, it or the ball would be past half court.
    ahead_s: float = 1.3
    ball_ahead_s: float = 0.3
    ball_past_m: float = 1.0         # the ball this far past it, players are never all on one side
    leave_mps: float = 0.8           # play moves towards the other half: at least this fast
    near_m: float = 9.0              # a ball further along the court from the middle of the players is not the game ball
    settle_s: float = 4.0            # and don't change back within this long
    stay_m: float = 5.0              # players this far inside the half and not leaving: the ball alone changes nothing
    wrong_m: float = 3.0             # players this far inside the other half and not coming: it was a mistake, go back
    wrong_s: float = 0.5
    first_s: float = 1.0             # but after this long when it had only just found play
    side_s: float = 0.3              # smoothing of where play is and how it moves
    min_players: int = 3
    players_smooth_s: float = 0.2
    # Nothing to follow
    empty_s: float = 0.5             # nobody left in this half: go to the other one
    lost_s: float = 1.5              # still nobody there: go to half court
    look_s: float = 4.0              # nobody there either: look at each half this long, once
    rest_s: float = 30.0             # then wait at half court this long
    blind_s: float = 1.0             # no new pictures: stop

    def stations(self) -> tuple:
        """Where the camera hangs and what it looks at, for the right half and for half court."""
        if self.style == "above":
            return (self.above_eye, self.above_aim), (self.above_mid_eye, self.above_mid_aim)
        return (self.side_eye, self.side_aim), (self.side_mid_eye, self.side_mid_aim)


@dataclass
class Config:
    court: CourtConfig = field(default_factory=CourtConfig)
    view: ViewConfig = field(default_factory=ViewConfig)
    rig: RigConfig = field(default_factory=RigConfig)
    gimbal: GimbalConfig = field(default_factory=GimbalConfig)
    track: TrackConfig = field(default_factory=TrackConfig)
    director: DirectorConfig = field(default_factory=DirectorConfig)
    detector: DetectorConfig = field(default_factory=DetectorConfig)


def load_config(path: Optional[str] = None) -> Config:
    cfg = Config()
    if path:
        import yaml
        with open(path, encoding="utf-8") as f:
            _merge(cfg, yaml.safe_load(f) or {})
    return cfg
