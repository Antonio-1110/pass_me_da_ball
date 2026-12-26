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
    # "above": hangs over the court behind the attack, looks at the basket and goes from side to side with play.
    # "side": hangs next to the court and looks across it. A steadier picture that loses the ball less often.
    style: str = "above"
    # The picture of the right half: where the camera hangs and the point it looks at. The left half is its mirror image.
    eye: tuple = (16.0, -2.0, 6.8)
    aim: tuple = (20.0, 5.0, 1.0)
    wide_eye: tuple = (14.0, -2.0, 7.0)      # half court: to find play again
    wide_aim: tuple = (14.0, 5.0, 1.0)
    above_eye: tuple = (9.5, 7.5, 6.8)
    above_aim: tuple = (19.0, 7.5, 1.0)
    above_wide_eye: tuple = (14.0, 1.0, 7.0)
    above_wide_aim: tuple = (14.0, 8.0, 1.0)
    # Side to side, for "above". Play that stays within slack_m of the middle of the picture does not move the camera.
    sway: float = 0.8                # how far it goes along, 1: as far as play
    sway_m: float = 4.0              # and at most this far from the middle of the court
    slack_m: float = 2.0
    sway_s: float = 2.0              # smoothing of where play is
    # When play changes ends, "above" has to turn right round. It swings out to the near side of the court on the
    # way and looks across it, so that play passes in front of the camera and never under it.
    turn_y: float = 1.0
    turned_m: float = 4.0            # this close to its new place it goes back to the middle
    turn_speed: float = 90.0         # deg/s and deg/s2
    turn_accel: float = 240.0
    turn_gain: float = 2.2
    # Show the other half once play moves that way and, going on for ahead_s, it or the ball would be past half court.
    ahead_s: float = 1.3
    ball_ahead_s: float = 0.3
    ball_past_m: float = 1.0         # the ball this far past it, players are never all on one side
    leave_mps: float = 0.8           # play moves towards the other half: at least this fast
    follow_mps: float = 1.8          # this fast: keep the ball within travel_zone already
    near_m: float = 9.0              # a ball further along the court from the middle of the players is not the game ball
    settle_s: float = 4.0            # and don't change back within this long
    stay_m: float = 5.0              # players this far inside the half and not leaving: the ball alone changes nothing
    wrong_m: float = 3.0             # players this far inside the other half and not coming: it was a mistake, go back
    wrong_s: float = 0.5
    first_s: float = 1.0             # but after this long when it had only just found play
    side_s: float = 0.3              # smoothing of where play is and how it moves
    min_players: int = 3
    players_smooth_s: float = 0.2
    # Shares of half the picture: 0 middle, 1 edge.
    zone: float = 1.0                # leave the view only if the ball goes further out than this ...
    inner: float = 0.60              # ... and then bring it back to here
    travel_zone: float = 0.7         # keep it this close to the middle while play and camera go to the other half
    back_s: float = 1.0              # go back to the usual view after the ball was well inside it for this long
    aim_speed: float = 10.0          # how fast the point it looks at may move, m/s
    aim_accel: float = 14.0
    aim_gain: float = 1.8
    aim_ease_s: float = 0.25
    # Nothing to follow
    empty_s: float = 0.5             # nobody left in this half: look at the other one ...
    cross_s: float = 2.0             # ... which takes this long
    lost_s: float = 1.5              # still nobody: go to the wide picture
    look_s: float = 4.0              # nobody there either: look at each half this long, once
    rest_s: float = 30.0             # then wait at the wide picture this long
    blind_s: float = 1.0             # no new pictures: stop

    def wide(self) -> tuple:
        """The wide picture: where the camera hangs and what it looks at. It starts there."""
        return (self.above_wide_eye, self.above_wide_aim) if self.style == "above" else (self.wide_eye, self.wide_aim)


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
