import math

import numpy as np
import pytest

from overcam.camera import OverheadCamera
from overcam.config import Config, load_config
from overcam.director import Director
from overcam.rig import G, Glide, Rig
from overcam.stations import mirror, stations
from overcam.sim import COLUMNS, Plant, Setup, play, score
from overcam.view import View, direction, floor
from rebounder.tracker import Detection

COL = {k: i for i, k in enumerate(COLUMNS)}


def test_pixels_and_directions():
    v = View(Config().view)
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
    c = Config().rig
    rig = Rig(c)
    for p in ((16, -2, 6.8), (5, 13, 5.5), (14, 6, 7.2)):
        for accel in ((0, 0, 0), (1.2, -0.5, 0.3)):
            t = rig.tensions(p, accel)
            _, u = rig.lines(p)
            assert t @ u == pytest.approx(c.mass_kg * (np.array(accel) + (0, 0, G)))
            assert t.min() >= c.min_tension - 1e-6 and t.max() <= c.max_tension + 1e-6


def test_place_from_cable_lengths():
    rig = Rig(Config().rig)
    p = np.array([9.0, 3.0, 6.1])
    t = rig.tensions(p)
    assert rig.locate(rig.paid_out(p, t), t, (14, 0, 7)) == pytest.approx(p, abs=1e-6)


def test_winch_speeds_move_the_camera_as_asked():
    rig = Rig(Config().rig)
    p, v, t = np.array([9.0, 3.0, 6.1]), np.array([1.0, -0.4, 0.2]), rig.tensions((9.0, 3.0, 6.1))
    after = rig.lines(p + v * 1e-4)[0]
    assert rig.line_speeds(p, v, t, t) == pytest.approx((after - rig.lines(p)[0]) / 1e-4, abs=1e-3)
    fast = rig.line_speeds(p, v * 100, t, t)
    assert abs(fast).max() == pytest.approx(rig.c.max_line_speed)


def test_refuses_a_rig_that_cannot_hold_the_camera():
    c = Config()
    c.rig.low = (5.0, -4.0, 5.5)                                # right between two pulleys
    with pytest.raises(ValueError, match="cannot hold"):
        OverheadCamera(c, detect=False)


def test_a_glide_is_gentle_and_does_not_overshoot():
    c = Config().rig
    g, x, speeds = Glide((0, 0, 0), c.max_speed, c.max_accel, 2.0, c.ease_s), [], [np.zeros(3)]
    for _ in range(50 * 10):
        g.step((6.0, 0, 0), 0.02)
        x.append(g.p[0])
        speeds.append(g.v.copy())
    assert x[-1] == pytest.approx(6.0, abs=0.01) and max(x) < 6.02
    assert np.linalg.norm(np.diff(speeds, axis=0), axis=1).max() / 0.02 <= c.max_accel + 1e-6


def test_a_glide_stays_in_its_box_wherever_it_is_sent():
    c, r = Config().rig, np.random.default_rng(0)
    low, high = np.array(c.low), np.array(c.high)
    g, out = Glide((14, 0, 6.5), c.max_speed, c.max_accel, 2.0, c.ease_s, (low, high)), 0.0
    for i in range(50 * 600):
        if i % 40 == 0:
            goal = np.where(r.random(3) < 0.5, low, high) if r.random() < 0.7 else r.uniform(low, high)
        g.step(goal, 0.02)
        out = max(out, (low - g.p).max(), (g.p - high).max())
    assert out < 0.05


# -- stations -------------------------------------------------------------------
def test_stations_and_their_mirror_images():
    c = Config()
    all_of = stations(c, Rig(c.rig))
    n = len(c.director.right)
    assert n > 1 and len(all_of) == 2 * n + 1
    for i, place in enumerate(c.director.right):
        a, b = all_of[1, i], all_of[-1, i]
        assert a.name == f"right {i + 1}" and a.eye == pytest.approx(place[:3])
        assert a.eye[0] + b.eye[0] == pytest.approx(28) and a.look == pytest.approx((-b.look[0], b.look[1]))
    c.director.left = [[18.0, 3.0, 6.0, 8.0, 7.0, 1.0]]         # or places of its own
    assert stations(c, Rig(c.rig))[-1, 0].eye == pytest.approx((18, 3, 6))


def test_every_station_covers_its_half():
    c = Config()
    v = View(c.view)
    for (half, i), q in stations(c, Rig(c.rig)).items():
        if half:
            seen = [v.inside(*v.pixel(*direction(q.eye, (14 + half * x, y, 1.0))[:2], *q.look))
                    for x in np.arange(0.5, 14, 0.5) for y in np.arange(0.25, 15, 0.5)]
            assert np.mean(seen) > 0.85, q.name


@pytest.mark.parametrize("place, why", [
    ([16.0, -2.0, 3.0, 20.0, 5.0, 1.0], "right 2 is outside the box"),
    ([14.0, 12.0, 6.8, 14.5, 2.0, 1.0], "right 2: the gimbal"),
    ([14.0, 2.0, 6.8, 14.0, 2.1, 1.0], "right 2: the gimbal"),
    ([14.0, 2.0, 6.8, 20.0, 5.0], "right 2: six numbers"),
])
def test_refuses_a_station_that_cannot_be(place, why):
    c = Config()
    c.director.left = [mirror(c.director.right[0], 28.0)]
    c.director.right[1] = place
    with pytest.raises(ValueError, match=why):
        OverheadCamera(c, detect=False)


# -- director -----------------------------------------------------------------
def director(n=1, **k):
    c = Config()
    for name, value in k.items():
        setattr(c.director, name, value)
    return Director(c.director, c.court, {1: n, -1: n, 0: 1})


def feet(x, n=10):
    return [np.array([x + d, 3.0 + d, 0.0]) for d in np.linspace(-3, 3, n)]


def run(d, xs, dt=0.1, start=0.0, at=(0, 0), flight=4.0):
    """Players at xs, one place per dt; every flight takes 4 s. The states, as "to right 0" and "right 0"."""
    out, to, left = [], at, 0.0
    for i, x in enumerate(xs):
        t = start + i * dt
        if x is not None:
            d.see_players(t, feet(x))
        o = d.update(t, at, None)
        if o.to != to:
            to, left = o.to, flight
        left -= dt
        at = to if left <= 0 else None
        out.append(("" if at == to else "to ") + f"{ {1: 'right', -1: 'left', 0: 'half court'}[to[0]] } {to[1]}")
    return out


def states(o):
    return [q for i, q in enumerate(o) if i == 0 or q != o[i - 1]]


RIGHT = [21 + 2 * math.sin(i / 5) for i in range(80)]
THERE = list(np.arange(21, 7, -0.4))


def test_the_states_of_a_change_of_ends():
    o = states(run(director(), RIGHT + THERE + [7.0] * 60))
    assert o == ["to right 0", "right 0", "to half court 0", "to left 0", "left 0"]


def test_stays_at_half_court_while_play_is_held_up_there():
    held = [14 + 2.5 * math.sin(i / 8) for i in range(200)]
    o = states(run(director(), RIGHT + THERE[:18] + held + list(np.arange(14, 21, 0.4)) + [21.0] * 60))
    assert o == ["to right 0", "right 0", "to half court 0", "half court 0", "to right 0", "right 0"]


def test_the_ball_must_leave_half_court_too():
    d = director()
    for i in range(80):
        d.see_players(i * 0.1, feet(19.0))
        o = d.update(i * 0.1, (0, 0), 13.0)
    assert o.to == (0, 0)
    for i in range(80, 90):
        d.see_players(i * 0.1, feet(19.0))
        o = d.update(i * 0.1, (0, 0), 16.0)
    assert o.to == (1, 0)


def test_the_next_angle_each_time_play_comes_back():
    lap = RIGHT + THERE + [7.0] * 60 + THERE[::-1]
    o = states(run(director(3, rotate_s=0.0), lap * 4))
    assert [q for q in o if q.startswith("right")] == ["right 0", "right 1", "right 2", "right 0"]
    assert [q for q in o if q.startswith("left")] == ["left 0", "left 1", "left 2", "left 0"]


def test_another_angle_when_play_stays_for_long():
    o = run(director(2, rotate_s=10.0), [21.0] * 400)
    assert states(o) == ["to right 0", "right 0", "to right 1", "right 1", "to right 0", "right 0"]
    assert o.count("right 1") == pytest.approx(100, abs=3)
    assert states(run(director(2, rotate_s=0.0), [21.0] * 400)) == ["to right 0", "right 0"]


def test_no_new_angle_while_play_is_moving():
    d = director(2, rotate_s=5.0)
    run(d, [18.8] * 75)
    o = run(d, [18.8 + 0.25 * i for i in range(32)], start=7.5, at=(1, 0))
    assert states(o) == ["right 0"]


def test_people_next_to_the_court_do_not_count():
    d = director()
    d.see_players(0.0, feet(20.0, 4) + [np.array([x, 17.0, 0.0]) for x in range(12)])
    assert d.players == pytest.approx(20.0)


def test_a_ball_far_from_everybody_does_not_count():
    d = director()
    d.see_players(0.0, feet(22.0))
    o = d.update(0.0, (0, 0), 6.0)
    assert o.why == "players" and o.to == (1, 0)


def test_an_empty_half_means_play_is_in_the_other_one():
    assert states(run(director(), [21.0] * 60 + [None] * 30)) == ["to right 0", "right 0", "to left 0"]


def test_nobody_anywhere_half_court_then_a_look_at_each_half():
    o = states(run(director(), [21.0] * 60 + [None] * 600))
    tour = ["to right 0", "right 0", "to left 0", "left 0", "to half court 0", "half court 0"]
    assert o == tour * 2


def test_no_pictures_means_stop():
    d = director()
    run(d, [21.0] * 30)
    assert d.update(3.0, (1, 0), None, fresh=False).to is None


def test_a_wrong_find_of_the_ball_does_not_send_it_to_the_empty_half():
    d = director()
    for i in range(100):
        d.see_players(i * 0.1, feet(6.0))
        x = 6.0 if i < 80 else 6.0 + (i - 80)                   # "the ball" goes to the other half, nobody follows
        o = d.update(i * 0.1, (-1, 0), x)
    assert o.to == (-1, 0)


def test_goes_back_soon_after_a_wrong_change():
    d = director()
    run(d, [6.0] * 20)
    d.half, d._t_half = 1, 1.9
    assert run(d, [6.0] * 10, start=2.0, at=None)[-1] == "to left 0"


# -- the whole thing ----------------------------------------------------------
def hang(cfg=None):
    cfg = cfg or Config()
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


def one():
    c = Config()
    c.director.right = c.director.right[:1]
    return c


def test_flies_to_play_and_then_hangs_still():
    cam, plant = hang(one())
    cmds = fly(cam, plant, 10, pictures=people_at(cam, 20.0))
    q = cam.stations[1, 0]
    assert cmds[-1].state == "right 1"
    assert plant.p == pytest.approx(q.eye, abs=0.06)
    assert (plant.pan, plant.tilt) == pytest.approx(q.look, abs=0.8)
    where = []
    for k in range(20):
        fly(cam, plant, 0.1, 10 + k / 10, people_at(cam, 18.0 + k / 5))
        where.append((*plant.p, plant.pan / 50, plant.tilt / 50))
    assert np.ptp(where, axis=0).max() < 0.01


def test_a_change_of_ends_is_one_flight_that_turns_one_way():
    cam, plant = hang(one())
    fly(cam, plant, 10, pictures=people_at(cam, 20.0))
    track = []
    for k in range(100):
        fly(cam, plant, 0.1, 10 + k / 10, people_at(cam, max(20 - 0.6 * k, 7)))
        track.append((*cam.path.p, cam.angles.p[0]))
    track, a, b = np.array(track), cam.stations[1, 0].eye, cam.stations[-1, 0].eye
    assert track[-1, :3] == pytest.approx(b, abs=0.05)
    assert np.diff(track[:, 0]).min() > -0.01 and np.diff(track[:, 3]).max() < 0.3
    fast = np.diff(track[:, 0]) > 0.15                                 # it does not stop at half court
    assert np.diff(np.flatnonzero(fast)).max() == 1


def test_visits_every_angle():
    cfg = Config()
    cfg.director.rotate_s = 2.0
    cam, plant = hang(cfg)
    cmds = fly(cam, plant, 40, pictures=people_at(cam, 21.0))
    names = [c.state for i, c in enumerate(cmds) if i == 0 or c.state != cmds[i - 1].state]
    assert [n for n in names if n.startswith("right")][:4] == ["right 1", "right 2", "right 3", "right 1"]


def test_starts_from_wherever_it_hangs():
    cfg = one()
    cam, plant = hang(cfg)
    rig = Rig(cfg.rig)
    plant.p = np.array([12.0, 7.0, 6.2])
    plant.tension = rig.tensions(plant.p)
    plant.out = rig.paid_out(plant.p, plant.tension)
    cmds = fly(cam, plant, 14, pictures=people_at(cam, 20.0))
    assert not cam.fault and cmds[-1].state == "right 1"


def test_no_pictures_no_flight():
    cam, plant = hang(Config())
    fly(cam, plant, 0.8, pictures=people_at(cam, 20.0))
    cmds = fly(cam, plant, 4.2, 0.8)
    assert cmds[-1].state == "stopped"
    a = plant.p.copy()
    fly(cam, plant, 1.0, 5.0)
    assert plant.p == pytest.approx(a, abs=0.01) and 10.5 < plant.p[0] < 13.9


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
    for k in range(90):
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
    runs = [play(k, 30) for k in (1, 2)]
    assert np.mean([score(r)["ball in picture %"] for r in runs]) > 80
    c = Config().rig
    for r in runs:
        assert r[:, COL["tmin"]].min() > 0 and r[:, COL["tmax"]].max() < c.max_tension
        assert r[:, COL["z"]].min() > c.low[2] - 0.1


def test_config_file(tmp_path):
    f = tmp_path / "c.yaml"
    f.write_text("view: {hfov_deg: 75}\nrig: {mass_kg: 7}\ndirector:\n  right:\n  - [10, 2, 6, 19, 7, 1]\n")
    c = load_config(str(f))
    assert c.view.hfov_deg == 75 and c.rig.mass_kg == 7 and c.rig.preload == 120
    assert [q.name for q in stations(c, Rig(c.rig)).values()] == ["right 1", "left 1", "half court"]
