import json
import math

import cv2
import numpy as np
import pytest

from rebounder.tracker import Detection
from streamcam.app import line, try_on
from streamcam.camera import StreamCamera
from streamcam.config import Config, load_config
from streamcam.director import Director
from streamcam.sim import play, score
from streamcam.track import BallPicker
from streamcam.view import View

EVERYWHERE = lambda az, el: True        # noqa: E731


def test_pixels_and_directions():
    cfg = Config().view
    cfg.tilt_deg = 7.0
    v = View(cfg)
    for az, el, pan in ((12.0, -9.0, 0.0), (-31.0, 4.0, -20.0), (44.0, -15.0, 30.0)):
        assert v.direction(*v.pixel(az, el, pan), pan) == pytest.approx((az, el))
    assert v.pixel(10, -7, 0)[0] > v.w / 2                      # + is right
    assert v.direction(v.w / 2, v.h / 2, 0) == pytest.approx((0, -7))


def test_cut_shows_what_a_turned_camera_would_see():
    cfg = Config().view
    cfg.size, cfg.tilt_deg = (640, 360), 5.0
    v = View(cfg)
    f = 600 / math.tan(math.radians(55))
    wide = np.zeros((900, 1200, 3), np.uint8)
    az, el = 25.0, -8.0
    x = 600 + f * math.tan(math.radians(az))
    y = 450 - f * math.tan(math.radians(el)) / math.cos(math.radians(az))
    cv2.circle(wide, (round(x), round(y)), 6, (255, 255, 255), -1)
    got = np.argwhere(v.cut(wide, 110, 20.0)[..., 0] > 128).mean(0)[::-1]
    assert got == pytest.approx(v.pixel(az, el, 20.0), abs=1.5)


def follow(picker, path, spare=None, start=0.0):
    for i, p in enumerate(path):
        finds = ([(*p, 10.0)] if p is not None else []) + ([(*spare, 9.0)] if spare else [])
        picker.observe(start + i * 0.1, finds, EVERYWHERE)
    return picker.ball


def dribble(n, az=0.0, speed=5.0):
    return [(az + speed * 0.1 * i, -6 + 2 * math.sin(i)) for i in range(n)]


def test_a_ball_that_lies_still_is_never_the_game_ball():
    p = BallPicker(Config().track)
    assert follow(p, [None] * 40, spare=(12.0, -9.0)) is None


def test_the_game_ball_does_not_get_stuck_on_a_spare_one():
    p = BallPicker(Config().track)
    b = follow(p, dribble(50), spare=(12.0, -7.0))              # goes right past it
    assert b.x[0, 0] == pytest.approx(24.5, abs=1.5)


def test_a_pass_is_followed_and_a_far_stray_find_is_not():
    p = BallPicker(Config().track)
    follow(p, dribble(20, speed=0.0))
    p.observe(2.0, [(30.0, 3.0, 10.0)], EVERYWHERE)
    assert abs(p.ball.x[0, 0]) < 1
    b = follow(p, [(3.0 * i, -2.0 + 0.3 * i) for i in range(1, 9)], start=2.1)
    assert b.x[0, 0] == pytest.approx(24, abs=1)


class At:
    """A ball whose direction is known."""
    def __init__(self, az, speed=0.0, seen=0.0):
        self.x, self.speed, self.seen = np.array([[az, 0.0], [speed, 0.0]]), speed, seen

    def at(self, t):
        return self.x[0, 0], 0.0, self.speed


def drive(director, ball, seconds, pan=0.0):
    out = []
    for i in range(int(seconds * 30)):
        ball.seen = i / 30
        cmd = director.update(i / 30, pan, ball)
        pan += cmd.speed_dps / 30
        out.append((pan, cmd.speed_dps, cmd.turning))
    return np.array(out)


def test_holds_the_view_of_a_half_whatever_the_ball_does_there():
    c = Config()
    d, pan, home = Director(c.director, c.motor, 37.5), 0.0, c.director.half_court_deg
    pans, turning = [], []
    for i in range(30 * 20):
        t = i / 30
        # the ball goes from side to side for 10 s, then play moves to the other half
        d.players, d._t_players = max(35 - 25 * max(t - 10, 0), -40), t
        az = d.players + (18 * math.sin(2 * t) if t < 10 else 0)
        cmd = d.update(t, pan, At(az, seen=t))
        pan += cmd.speed_dps / 30
        pans.append(pan)
        turning.append(cmd.turning)
    assert pans[120] == pytest.approx(home, abs=5)
    assert np.ptp(pans[120:290]) == 0
    assert pans[-1] == pytest.approx(-home, abs=5)
    assert sum(b and not a for a, b in zip(turning[120:], turning[121:])) == 1     # one turn
    assert max(np.diff(pans[300:])) < 0.01                                          # never back
    assert abs(np.diff(pans, 2)).max() * 900 <= c.motor.max_accel_dps2 + 1e-6


def test_stays_inside_its_travel():
    c = Config()
    c.motor.max_deg = 20.0
    run = drive(Director(c.director, c.motor, 30), At(60.0), 6)
    assert 15 < run[-1, 0] <= 20.5


def test_stops_when_no_pictures_come():
    cam = StreamCamera(Config(), detect=False)
    v = cam.view
    speeds = []
    for i in range(150):
        t = i / 30
        if t < 2 and i % 3 == 0:
            u, w = v.pixel(28 + 3 * math.sin(i), -5 + 2 * math.sin(i), cam.pan)
            cam.take(t, [Detection(u, w, 10.0)])
        speeds.append(cam.control(t).speed_dps)
    assert max(speeds) > 5
    assert speeds[-1] == 0


def test_goes_to_a_half_that_is_not_far():
    c = Config()
    c.motor.min_deg, c.motor.max_deg = -17.5, 17.5
    assert drive(Director(c.director, c.motor, 37.5), At(20.0), 5)[-1, 0] > 13


def test_looks_at_both_ends_then_waits_in_the_middle():
    c = Config()
    d, pan, out = Director(c.director, c.motor, 30), 0.0, []
    for i in range(30 * 24):
        cmd = d.update(i / 30, pan, None)
        pan += cmd.speed_dps / 30
        out.append(pan)
    assert max(out) > 25 and min(out) < -25
    assert abs(out[-1]) < 9 and np.ptp(out[-120:]) < 0.1


def test_commands_count_from_when_the_motor_gets_them():
    cfg = Config()
    cfg.motor.delay_s = 0.1
    cam = StreamCamera(cfg, detect=False)
    cam._sent.append((0.0, 10.0))
    assert cam._turned(0.0, 0.3) == pytest.approx(2.0)
    assert cam._turned(0.3, 0.4) == pytest.approx(1.0)


def test_an_encoder_is_believed():
    cam = StreamCamera(Config(), detect=False)
    assert cam.control(0.0, measured_pan=12.0).pan_deg == 12.0


def test_keeps_made_up_games_in_the_picture():
    s = [score(play(k, 40), 30) for k in (1, 2, 3)]
    fixed = [score(play(k, 40, mode="fixed"), 30) for k in (1, 2, 3)]
    mean = lambda q: np.mean([z["ball in picture %"] for z in q])        # noqa: E731
    assert mean(s) > 85 and mean(s) > mean(fixed) + 20


def test_try_on_a_wide_video(tmp_path):
    """A bright spot stands in for the ball, a stub for the network."""
    cfg = Config()
    cfg.view.size = (320, 180)
    wide_f = 320 / math.tan(math.radians(60))
    src = str(tmp_path / "wide.mp4")
    w = cv2.VideoWriter(src, cv2.VideoWriter_fourcc(*"mp4v"), 30, (640, 360))
    for i in range(120):
        frame = np.zeros((360, 640, 3), np.uint8)
        x = 320 + wide_f * math.tan(math.radians(min(i * 0.5, 35)))
        cv2.circle(frame, (round(x), 180 + round(12 * math.sin(i / 3))), 4, (255, 255, 255), -1)
        w.write(frame)
    w.release()

    class Spot(StreamCamera):
        def see(self, t, picture):
            ys, xs = np.nonzero(picture[..., 0] > 128)
            self.take(t, [Detection(xs.mean(), ys.mean(), 5.0)] if len(xs) else [])

    out = str(tmp_path / "out.mp4")
    cmds = try_on(cfg, src, 120, out, stream=Spot(cfg, detect=False))
    assert len(cmds) == 120 and cmds[-1].pan_deg > 18
    assert set(json.loads(line(cmds[-1]))) == {"t", "speed_dps", "turning", "pan_deg", "aim_deg", "why"}
    cap = cv2.VideoCapture(out)
    assert cap.get(cv2.CAP_PROP_FRAME_COUNT) == 120


def test_config_file(tmp_path):
    f = tmp_path / "c.yaml"
    f.write_text("view: {hfov_deg: 75}\nmotor: {max_speed_dps: 40}\n")
    c = load_config(str(f))
    assert c.view.hfov_deg == 75 and c.motor.max_speed_dps == 40 and c.motor.max_accel_dps2 == 120
