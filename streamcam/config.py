"""
config.py

Every tunable of the streaming camera. Angles in degrees, + is to the right.
Values marked ASSUMED depend on a mount and motor that are not chosen yet.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from passer.config import _merge
from rebounder.config import DetectorConfig


@dataclass
class ViewConfig:
    size: tuple = (1920, 1080)
    hfov_deg: float = 75.0           # ASSUMED: measure your lens (streaming resolution, stabilisation off)
    tilt_deg: float = 0.0            # how far the camera looks down
    delay_s: float = 0.05            # ASSUMED: from the light to the picture arriving here


@dataclass
class MotorConfig:
    max_speed_dps: float = 60.0      # ASSUMED
    max_accel_dps2: float = 120.0    # ASSUMED
    min_deg: float = -70.0           # ends of travel; 0 is where the camera points at the start
    max_deg: float = 70.0
    delay_s: float = 0.05            # ASSUMED: from command to movement


@dataclass
class TrackConfig:
    new_gate_dps: float = 90.0       # the second find: this fast at most, nothing is known about its speed yet
    max_gate_deg: float = 6.0        # later ones: this far at most from where it should be
    size_ratio: float = 1.5          # and it can't be this much bigger or smaller
    accel_dps2: float = 250.0        # how suddenly its direction changes: a dribble, a pass
    max_dps: float = 60.0            # it never crosses the view faster than this (a hard pass 10 m away)
    noise_deg: float = 0.4           # pixels are good to 0.05; the rest is not knowing the pan exactly
    confirm: int = 4                 # finds before it counts, at least half of the pictures it could be in
    moved_deg: float = 1.5           # and it moved this much within 2 s: the game ball never lies still for long
    switch_s: float = 0.25           # the ball hasn't been found for this long: take another one that was
    coast_s: float = 0.25            # hidden this long: believe it went on as it was
    lost_s: float = 0.8
    # A ball that stays within still_deg is a spare one, or play has stopped.
    still_deg: float = 0.6
    still_s: float = 0.8             # for a ball that was never the game ball
    ball_still_s: float = 2.0        # for the one that is followed
    remember_s: float = 60.0         # where spare balls lie ...
    spare_misses: int = 30           # ... unless they are gone: pictures of the place without one
    search_every: int = 10           # frames: look at the whole picture even while the ball is tracked
    people_every: int = 3            # frames


@dataclass
class DirectorConfig:
    """Parts of the picture are given as a share of half its width: 0 middle, 1 edge."""
    half_court_deg: float = 30.0     # where the camera points to show one half of the court
    # Show the other half once play moves that way and, going on for ahead_s, would be this close to half court.
    side_deg: float = 0.0
    ahead_s: float = 1.0
    settle_s: float = 2.5            # and don't change back within this long
    side_s: float = 0.3              # smoothing of where play is and how it moves
    exit: float = 0.35               # lost out here, on the side of the other half: that is where it went
    leave_dps: float = 6.0           # play moves towards the other half: at least this fast
    min_players: int = 3             # fewer moving people than this don't count as play
    ball_zone: float = 0.85          # leave that view only as far as it takes to keep the ball within this
    leave_zone: float = 0.4          # tighter while play moves towards the other half
    start: float = 0.50              # when: start turning if the aim is this far off ...
    wait_s: float = 0.4              # ... for this long ...
    edge: float = 0.90               # ... or at once if the ball is this far out
    stop: float = 0.10               # stop once the aim is this close
    gain: float = 1.3                # how fast: deg/s for every degree off
    calm_dps: float = 45.0           # no faster than this, unless the ball is at the edge or lost
    edge_gain: float = 3.0           # with the ball out at the edge
    lead_s: float = 0.15             # look this far ahead
    smooth_s: float = 0.35           # time constant for the aim's speed
    run_dps: float = 10.0            # play that moves this fast goes to the other end: keep up with it fully
    players_smooth_s: float = 0.4
    ease_s: float = 0.25             # rounds off starts and stops
    # Somebody who was in the same place (this close) in half of the last looks is a spectator.
    stand_deg: float = 0.7
    looks: int = 4
    # Ball and players lost for this long: look at one end of the court, then the other.
    search_after_s: float = 1.2
    search_run_s: float = 0.2        # lost while play was on its way to the other half: go there at once
    search_wait_s: float = 1.0       # look there for this long
    search_turns: int = 4            # after this many ends (a break, the game is over) wait at half court ...
    rest_s: float = 15.0             # ... this long before looking again
    blind_s: float = 1.0             # no new pictures: stop


@dataclass
class Config:
    view: ViewConfig = field(default_factory=ViewConfig)
    motor: MotorConfig = field(default_factory=MotorConfig)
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
