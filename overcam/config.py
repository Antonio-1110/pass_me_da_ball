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
    # The stations: the fixed places where the camera hangs. Each is x, y, z of the camera and of the point it looks at.
    # tools/overhead_planner.html shows them in 3D and writes these lines.
    right: list = field(default_factory=lambda: [
        [10.0, 2.0, 6.8, 18.5, 7.5, 1.0],             # over the near side, behind the attack
        [14.5, -2.0, 6.8, 20.0, 6.0, 1.0],            # beside the court
        [9.5, 4.5, 6.8, 19.0, 7.5, 1.0]])             # further behind the attack, towards the middle
    left: list = field(default_factory=list)          # none: the mirror image of `right`
    half_court: list = field(default_factory=lambda: [14.0, -2.0, 7.1, 14.0, 5.0, 1.0])
    # Every time play comes to a half it is shown from the next station of that half, and again after this long there.
    rotate_s: float = 15.0           # 0: only when play comes back
    calm_mps: float = 1.5            # not while play moves faster than this along the court
    turn_speed: float = 45.0         # at most, during a flight: deg/s and deg/s2
    turn_accel: float = 70.0
    gain: float = 2.0                # how sharply it brakes for a station
    ease_s: float = 0.35             # rounds off starts and stops of the turning
    there_m: float = 0.10            # this close to a station it has arrived ...
    there_deg: float = 1.5           # ... and looks nearly the right way
    # Leave a half once play moves away and, going on for ahead_s, it or the ball would be past half court.
    ahead_s: float = 1.3
    ball_ahead_s: float = 0.3
    ball_past_m: float = 1.0         # the ball this far past it, players are never all on one side
    leave_mps: float = 0.8           # play moves towards the other half: at least this fast
    near_m: float = 9.0              # a ball further along the court from the middle of the players is not the game ball
    # Every change goes over half court. It is also shown while play is held up there: ...
    held_m: float = 4.5              # the middle of the players is this close to half court ...
    held_mps: float = 1.5            # ... and moves slower than this along the court ...
    held_s: float = 0.8              # ... for this long
    # ... until play clearly leaves with the ball: the players are this far from half court, and going on for ahead_s would be
    out_now_m: float = 4.0
    out_m: float = 7.0
    out_s: float = 2.0               # or they have been out_now_m away for this long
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
