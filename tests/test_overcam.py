import math

import numpy as np
import pytest

from overcam.camera import OverheadCamera
from overcam.config import Config, load_config
from overcam.director import Director
from overcam.rig import G, Glide, Rig
from overcam.sim import COLUMNS, Plant, Setup, play, score
from overcam.view import View, direction, floor
from rebounder.tracker import Detection

def side():
    c = Config()
    c.director.style = "side"
    return c


COL = {k: i for i, k in enumerate(COLUMNS)}


def test_pixels_and_directions():
    v = View(side().view)
    for az, el, pan, tilt in ((12.0, -29.0, 0.0, 35.0), (-31.0, -4.0, -20.0, 10.0), (60.0, -70.0, 45.0, 60.0)):
        assert v.direction(*v.pixel(az, el, pan, tilt), pan, tilt) == pytest.approx((az, el))
    assert v.pixel(10, -30, 0, 30)[0] > v.w / 2                 # + is right
    assert v.pixel(0, -40, 0, 30)[1] > v.h / 2                  # lower things are lower in the picture
    assert v.direction(v.w / 2, v.h / 2, 0, 30) == pytest.approx((0, -30))


def test_a_line_of_sight_comes_down_where_the_thing_is():
    eye = np.array([12.0, -2.0, 6.8])
    assert floor(eye, *direction(eye, (20.0, 9.0, 0.0))[:2]) == pytest.approx((20, 9, 0))
    assert floor(eye, 0.0, 2.0) is None


# -- rig ----------------------------------------------------------------------
def test_cables_carry_the_weight_within_their_limits():
    c = side().rig
    rig = Rig(c)
    for p in ((16, -2, 6.8), (5, 13, 5.5), (14, 6, 7.2)):
        for accel in ((0, 0, 0), (1.2, -0.5, 0.3)):
            t = rig.tensions(p, accel)
            _, u = rig.lines(p)
            assert t @ u == pytest.approx(c.mass_kg * (np.array(accel) + (0, 0, G)))
            assert t.min() >= c.min_tension - 1e-6 and t.max() <= c.max_tension + 1e-6


def test_place_from_cable_lengths():
    rig = Rig(side().rig)
    p = np.array([9.0, 3.0, 6.1])
    t = rig.tensions(p)
    assert rig.locate(rig.paid_out(p, t), t, (14, 0, 7)) == pytest.approx(p, abs=1e-6)


def test_winch_speeds_move_the_camera_as_asked():
    rig = Rig(side().rig)
    p, v, t = np.array([9.0, 3.0, 6.1]), np.array([1.0, -0.4, 0.2]), rig.tensions((9.0, 3.0, 6.1))
    after = rig.lines(p + v * 1e-4)[0]
    assert rig.line_speeds(p, v, t, t) == pytest.approx((after - rig.lines(p)[0]) / 1e-4, abs=1e-3)
    fast = rig.line_speeds(p, v * 100, t, t)
    assert abs(fast).max() == pytest.approx(rig.c.max_line_speed)


def test_refuses_a_rig_that_cannot_hold_the_camera():
    c = side()
    c.rig.low = (5.0, -4.0, 5.5)                                # right between two pulleys
    with pytest.raises(ValueError, match="cannot hold"):
        OverheadCamera(c, detect=False)
    c = side()
    c.director.eye = (16.0, -2.0, 3.0)                          # down among the players
    with pytest.raises(ValueError, match="box"):
        OverheadCamera(c, detect=False)
    with pytest.raises(ValueError, match="style"):
        c = Config()
        c.director.style = "below"
        OverheadCamera(c, detect=False)
    c = side()
    c.director.aim = (16.0, -2.0, 1.0)
    with pytest.raises(ValueError, match="across"):
        OverheadCamera(c, detect=False)


def test_a_glide_is_gentle_and_does_not_overshoot():
    c = side().rig
    g, x, speeds = Glide((0, 0, 0), c.max_speed, c.max_accel, c.gain, c.ease_s), [], [np.zeros(3)]
    for _ in range(50 * 10):
        g.step((6.0, 0, 0), 0.02)
        x.append(g.p[0])
        speeds.append(g.v.copy())
    assert x[-1] == pytest.approx(6.0, abs=0.01) and max(x) < 6.02
    assert np.linalg.norm(np.diff(speeds, axis=0), axis=1).max() / 0.02 <= c.max_accel + 1e-6


def test_a_glide_stays_in_its_box_wherever_it_is_sent():
    c, r = side().rig, np.random.default_rng(0)
    low, high = np.array(c.low), np.array(c.high)
    g, out = Glide((14, 0, 6.5), c.max_speed, c.max_accel, c.gain, c.ease_s, (low, high)), 0.0
    for i in range(50 * 600):
        if i % 40 == 0:
            goal = np.where(r.random(3) < 0.5, low, high) if r.random() < 0.7 else r.uniform(low, high)
        g.step(goal, 0.02)
        out = max(out, (low - g.p).max(), (g.p - high).max())
    assert out < 0.05


# -- director -----------------------------------------------------------------
def director():
    c = side()
    return Director(c.director, c.court, c.gimbal, View(c.view))


def feet(x, n=10):
    return [np.array([x + d, 3.0 + d, 0.0]) for d in np.linspace(-3, 3, n)]


def run(d, xs, dt=0.1):
    """Players at xs, one place per dt; the camera is always where it is wanted."""
    eye, shots = d.shot(0)[0], []
    for i, x in enumerate(xs):
        if x is not None:
            d.see_players(i * dt, feet(x))
        s = d.update(i * dt, eye, None, None)
        eye = s.eye
        shots.append(s)
    return shots


def test_one_picture_for_each_half_and_one_change():
    s = run(director(), [21 + 2 * math.sin(i / 5) for i in range(80)] + list(np.arange(21, 7, -0.4)) + [7.0] * 40)
    views = [q.view for q in s]
    assert set(views[:80]) == {"right"} and views[-1] == "left"
    assert sum(a != b for a, b in zip(views, views[1:])) == 1
    assert s[0].eye[0] + s[-1].eye[0] == pytest.approx(28)      # mirror images
    assert s[0].eye[1] == s[-1].eye[1]                          # from the same side of the court


def test_people_next_to_the_court_do_not_count():
    d = director()
    d.see_players(0.0, feet(20.0, 4) + [np.array([x, 17.0, 0.0]) for x in range(12)])
    assert d.players == pytest.approx(20.0)


def test_the_view_moves_only_as_far_as_the_ball_needs():
    d = director()
    d.see_players(0.0, feet(21.0))
    eye, home = d.shot(1)
    middle = direction(eye, home)[:2]
    assert d.update(0.0, eye, middle, (20.0, 5.0)).aim == pytest.approx(home)
    far = direction(eye, (28.0, -0.5, 0.5))[:2]
    assert d._off(eye, home, far) > 1
    aim = d.update(0.02, eye, far, (27.5, 0.0)).aim
    assert d._off(eye, aim, far) == pytest.approx(d.c.inner, abs=0.05)
    held = d.update(0.04, eye, direction(eye, (27.8, -0.3, 0.5))[:2], (27.3, 0.0)).aim
    assert held == pytest.approx(aim)                           # and then stands still
    d.see_players(0.06, feet(21.0))
    assert d.update(0.06, eye, middle, (20.0, 5.0)).aim == pytest.approx(aim)
    d.see_players(1.2, feet(21.0))
    assert d.update(1.2, eye, middle, (20.0, 5.0)).aim == pytest.approx(home)


def test_a_ball_far_from_everybody_does_not_hold_the_camera():
    d = director()
    d.see_players(0.0, feet(22.0))
    eye, home = d.shot(1)
    s = d.update(0.0, eye, direction(eye, (6.0, 12.0, 0.5))[:2], (6.0, 12.0))
    assert s.why == "players" and s.aim == pytest.approx(home)


def test_an_empty_half_means_play_is_in_the_other_one():
    d = director()
    s = run(d, [21.0] * 10 + [None] * 40)
    assert s[9].view == "right" and s[30].view == "left"
    later = run(director(), [None] * 400)
    assert {q.view for q in later} == {"wide", "right", "left"} and later[-1].view == "wide"


def test_a_wrong_find_of_the_ball_does_not_send_it_to_the_empty_half():
    c = side()
    d = Director(c.director, c.court, c.gimbal, View(c.view))
    for i in range(100):
        d.see_players(i * 0.1, feet(6.0))
        x = 6.0 if i < 80 else 6.0 + (i - 80)                   # "the ball" goes to the other half, nobody follows
        s = d.update(i * 0.1, d.shot(-1)[0], (0.0, -30.0), (x, 7.0))
    assert s.view == "left"


def test_goes_back_soon_after_a_wrong_change():
    c = side()
    d = Director(c.director, c.court, c.gimbal, View(c.view))
    run(d, [6.0] * 20)
    d.half, d._t_half = 1, 1.9
    for i in range(20, 30):
        d.see_players(i * 0.1, feet(6.0))
        s = d.update(i * 0.1, d.shot(1)[0], None, None)
    assert s.view == "left"


# -- above the court ----------------------------------------------------------
def test_above_goes_from_side_to_side_with_play():
    c = Config()
    d = Director(c.director, c.court, c.gimbal, View(c.view))
    eye = d.shot(1)[0]
    ys = []
    for i in range(80):
        y = 7.0 + (i % 3) if i < 40 else 13.0
        d.see_players(i * 0.1, [np.array([20.0 + k, y, 0.0]) for k in range(4)])
        ys.append(d.update(i * 0.1, eye, None, None).eye[1])
    assert set(ys[:40]) == {7.5}                                # small moves of play don't move it
    assert 10.5 < ys[-1] <= 7.5 + c.director.sway_m


def test_above_turns_round_with_play_in_front_of_it():
    cam, plant = hang(Config())

    def players(x):
        def boxes(pose):
            out = []
            for p in feet(x) + [np.array([x, 11.0, 0.0])]:
                u, v = cam.view.pixel(*direction(pose.eye, p)[:2], pose.pan, pose.tilt)
                if cam.view.inside(u, v):
                    out.append((u - 20, v - 100, u + 20, v))
            return [], out
        return boxes
    fly(cam, plant, 12, pictures=players(20.0))
    assert plant.pan == pytest.approx(85, abs=8) and plant.p[0] == pytest.approx(9.5, abs=0.5) and plant.p[1] > 4
    pans, ys, tilts = [], [], []
    for k in range(100):
        fly(cam, plant, 0.1, 12 + k / 10, players(max(20.0 - 0.6 * k, 6.0)))
        pans.append(plant.pan)
        ys.append(plant.p[1])
        tilts.append(plant.tilt)
    assert pans[-1] == pytest.approx(-90, abs=15) and plant.p[0] == pytest.approx(18.5, abs=0.5)
    assert max(np.diff(pans)) < 3 and max(tilts) < 60           # one way round, and never looks straight down
    assert min(ys) < 4 and ys[-1] > ys[int(np.argmin(np.abs(pans)))]


def test_above_keeps_made_up_games_in_the_picture():
    assert np.mean([score(play(k, 30))["ball in picture %"] for k in (3, 4)]) > 75


# -- the whole thing ----------------------------------------------------------
def hang(cfg=None):
    cfg = cfg or side()
    cam = OverheadCamera(cfg, detect=False)
    return cam, Plant(cfg, Setup(), np.random.default_rng(0))


def fly(cam, plant, seconds, start=0.0, pictures=None):
    cmds = []
    for i in range(int(round(seconds * 50))):
        t = start + i / 50
        cmd = cam.control(t, plant.sensors())
        plant.step(cmd.line_speeds, cmd.pan_dps, cmd.tilt_dps, 0.02)
        if pictures and i % 5 == 0:
            cam.take(t, *pictures(plant.pose))
        cmds.append(cmd)
    return cmds


def people_at(cam, x):
    def boxes(pose):
        out = []
        for p in feet(x):
            u, v = cam.view.pixel(*direction(pose.eye, p)[:2], pose.pan, pose.tilt)
            if cam.view.inside(u, v):
                out.append((u - 20, v - 100, u + 20, v))
        return [], out
    return boxes


def test_flies_to_play_and_then_hangs_still():
    cam, plant = hang()
    fly(cam, plant, 8, pictures=people_at(cam, 18.0))
    eye, aim = cam.director.shot(1)
    assert plant.p == pytest.approx(eye, abs=0.06)
    az, el, _ = direction(plant.p, aim)
    assert (plant.pan, plant.tilt) == pytest.approx((az, -el), abs=0.8)
    where = []
    for k in range(20):
        fly(cam, plant, 0.1, 8 + k / 10, people_at(cam, 18.0))
        where.append(plant.p.copy())
    assert np.ptp(where, axis=0).max() < 0.01


def test_no_pictures_no_flight():
    cfg = side()
    cfg.director.eye = (21.0, -2.0, 6.8)
    cam, plant = hang(cfg)
    fly(cam, plant, 0.4, pictures=people_at(cam, 18.0))
    fly(cam, plant, 3.6, 0.4)
    a = plant.p.copy()
    fly(cam, plant, 1.0, 4.0)
    assert plant.p == pytest.approx(a, abs=0.01) and 14.1 < plant.p[0] < 18


@pytest.mark.parametrize("break_it, why", [
    (lambda s: s.tension.__setitem__(1, 0.0), "slack"),
    (lambda s: s.tension.__setitem__(1, 900.0), "too hard"),
    (lambda s: s.paid_out.__setitem__(1, math.nan), "no number"),
    (lambda s: s.paid_out.__iadd__((-1.0, 1.0, 1.0, -1.0)), "not where"),
])
def test_stops_for_good_when_something_is_wrong(break_it, why):
    cam, plant = hang()
    fly(cam, plant, 1.0, pictures=people_at(cam, 18.0))
    bad = plant.sensors()
    break_it(bad)
    cmd = cam.control(1.0, bad)
    assert why in cmd.why and not cmd.line_speeds.any() and cmd.pan_dps == 0
    assert not cam.control(1.02, plant.sensors()).line_speeds.any()
    cam.reset()
    assert "fault" not in cam.control(1.04, plant.sensors()).why


def test_a_ball_left_on_the_court_stays_a_spare_one_while_the_camera_flies():
    cam, plant = hang()
    ball = (15.0, 14.5, 0.12)

    def look(pose):
        az, el, dist = direction(pose.eye, ball)
        u, v = cam.view.pixel(az, el, pose.pan, pose.tilt)
        return [Detection(u, v, cam.view.f * 0.12 / dist * 1.35)], people_at(cam, 18.0)(pose)[1]
    for k in range(60):
        fly(cam, plant, 0.1, k / 10, look)
        assert cam.picker.ball is None
    assert abs(plant.p[0] - 14) > 1.5
    assert any(k.spare for k in cam.picker.tracks)


def test_a_ball_beside_the_court_is_not_even_considered():
    cam, plant = hang()
    fly(cam, plant, 0.1)

    def find(p):
        az, el, dist = direction(plant.p, p)
        return Detection(*cam.view.pixel(az, el, plant.pan, plant.tilt), cam.view.f * 0.12 / dist)
    cam.take(0.05, [find((15.0, 16.3, 0.12)), find((13.0, 9.0, 1.0)), find((15.0, 14.5, 2.5))])
    assert len(cam.finds) == 2


def test_keeps_made_up_games_in_the_picture():
    runs = [play(k, 30, side()) for k in (1, 2)]
    assert np.mean([score(r)["ball in picture %"] for r in runs]) > 80
    c = side().rig
    for r in runs:
        assert r[:, COL["tmin"]].min() > 0 and r[:, COL["tmax"]].max() < c.max_tension
        assert r[:, COL["z"]].min() > c.low[2] - 0.1


def test_config_file(tmp_path):
    f = tmp_path / "c.yaml"
    f.write_text("view: {hfov_deg: 75}\nrig: {mass_kg: 7}\n")
    c = load_config(str(f))
    assert c.view.hfov_deg == 75 and c.rig.mass_kg == 7 and c.rig.preload == 120
