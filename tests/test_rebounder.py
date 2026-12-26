import json
import threading
import urllib.error
import urllib.request
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from rebounder import area
from rebounder.app import RebounderPipeline, calibrate, load_camera, main, save_camera
from rebounder.config import RIM, Config, WideConfig, load_config
from rebounder.deliver import Rounds
from rebounder.dynamics import BallDynamics
from rebounder.fetch import Fetcher
from rebounder.geometry import Camera
from rebounder.intercept import plan
from rebounder.locate import Locator
from rebounder.nav import Area, Navigator, Person, Scene
from rebounder.odometry import Odometry
from rebounder.detector import BallDetector, BallNet, ObstacleNet
from rebounder.search import Search
from rebounder.sim import RealBall, _into_dock, random_shot, run_shot
from rebounder.tracker import BallTracker, Detection
from rebounder.wide import WideCamera

R = 0.12
HOME = (3.2, 3.0, -2.06)           # parked, facing the hoop
MOUNT = Camera.on_robot(Config().robot)
CAM = MOUNT.at(HOME)


def test_projection_round_trip():
    cam = CAM
    p = np.array([2.0, 0.5, 1.0])
    u, v, r = cam.project(p, R)[0]
    assert cam.sees(p)
    assert cam.locate(u, v, r, R) == pytest.approx(p, abs=1e-6)
    left, right = MOUNT.project(np.array([[3.0, 1, 1], [3.0, -1, 1]]), R)[:, 0]
    assert left < MOUNT.cx < right   # +y is to the robot's left


def test_calibration_recovers_the_camera(tmp_path):
    pose = (7.5, 0.5, 180.0)         # far enough back to see the whole board
    true = MOUNT.at((*pose[:2], np.pi))
    world = [[1.2, .9, 3.95], [1.2, -.9, 3.95], [1.2, .9, 2.9], [1.2, -.9, 2.9],
             list(RIM), [5.8, 2.45, 0], [5.8, -2.45, 0], [0, -2.45, 0]]
    rng = np.random.default_rng(0)
    px = true.project(np.array(world), R)[:, :2] + rng.normal(0, 1.0, (len(world), 2))
    f = tmp_path / "l.yaml"
    f.write_text(json.dumps({"robot": pose, "size": [1536, 864], "hfov_deg": 102, "points": [
        {"world": w, "pixel": p.tolist()} for w, p in zip(world, px)]}))
    calibrate(str(f), str(tmp_path / "cam.yaml"))
    cam = load_camera(str(tmp_path / "cam.yaml"))
    assert cam.pos == pytest.approx(MOUNT.pos, abs=0.1)
    ahead = np.array([3.0, 0.5, R])
    assert cam.project(ahead, R)[0] == pytest.approx(MOUNT.project(ahead, R)[0], abs=5)


def test_bounce_height_matches_the_fiba_drop_test():
    dyn = BallDynamics(Config())
    path = dyn.path(np.array([0, 0, 1.8 + R, 0, 0, 0]), False, 1.6, 0.002)
    first = np.argmax(path[:, 2] <= R + 0.01)
    assert 1.035 - 0.05 < path[first:, 2].max() - R < 1.085      # minus a little drag


def test_ball_ends_up_rolling_and_stops():
    dyn = BallDynamics(Config())
    path = dyn.path(np.array([0, 0, 2.0, 1.5, 0, 0]), False, 20, 0.02)
    assert path[-1, 2] == pytest.approx(R)
    assert np.linalg.norm(path[-1, 3:]) == pytest.approx(0, abs=1e-6)
    coarse = dyn.path(np.array([0, 0, 2.0, 1.5, 0, 0]), False, 20, 0.04)
    assert coarse[-1, 0] == pytest.approx(path[-1, 0], abs=0.15)


def _track(cams, seconds=0.5, deflect_at=None):
    """Noise-free ball, noisy cameras. Returns tracker and true state."""
    cfg, rng = Config(), np.random.default_rng(1)
    dyn, tr = BallDynamics(cfg), BallTracker(cfg)
    s = np.array([[3.0, -1.5, 2.0, 0.5, 1.5, 3.0]])
    for i in range(int(seconds * 60)):
        if deflect_at is not None and i == int(deflect_at * 60):
            s[0, 3:] = [-1.5, -1.0, 1.0]
        for cam in cams:
            u, v, r = cam.project(s[0, :3], R)[0] + rng.normal(0, [1, 1, 0.8])
            tr.update(i / 60, cam, [Detection(u, v, r)])
        truth = s[0]
        s, _ = dyn.step(s, 1 / 60, False)
    return tr, truth


def test_one_camera_gives_3d_position_and_velocity():
    tr, truth = _track([CAM])
    assert tr.ready
    assert np.linalg.norm(tr.x[:3] - truth[:3]) < 0.25    # 5 m away; mostly range error
    assert np.linalg.norm(tr.x[3:] - truth[3:]) < 0.6


def test_deflection_is_relearned():
    tr, truth = _track([CAM], 0.9, deflect_at=0.4)
    assert tr.ready
    view = (truth[:3] - CAM.pos) / np.linalg.norm(truth[:3] - CAM.pos)
    for error, across, along in ((tr.x[:3] - truth[:3], 0.1, 0.5), (tr.x[3:] - truth[3:], 0.5, 1.5)):
        depth = error @ view             # one camera needs longer to relearn this
        assert abs(depth) < along
        assert np.linalg.norm(error - depth * view) < across


def test_false_detections_do_not_move_the_track():
    tr, truth = _track([CAM])
    before = tr.x.copy()
    cam = CAM
    tr.update(tr.t, cam, [Detection(50, 50, 30)])
    tr.update(tr.t, cam, [Detection(1400, 800, 5)])
    assert tr.x == pytest.approx(before)


def _rolling(x, y, vx, vy):
    return BallDynamics(Config()).path(np.array([x, y, R, vx, vy, 0]), True, 8, 0.04)


def test_something_else_does_not_take_over_from_a_ball_on_the_floor():
    cfg = Config()
    tr, cam = BallTracker(cfg), MOUNT.at((0, 0, 0))
    ball, wall = (cam.project(np.array(p), 0.12)[0] for p in ((3, 0.5, 0.12), (5, -2, 2.0)))
    for i in range(20):
        tr.update(i / 30, cam, [Detection(*ball)])
    for i in range(20, 32):          # 0.4 s without the ball, but with a round thing on the wall
        tr.update(i / 30, cam, [Detection(*wall)])
    assert tr.ready and tr.x[:2] == pytest.approx((3, 0.5), abs=0.3)


def test_a_round_thing_on_the_wall_is_not_a_ball():
    cfg = Config()
    tr, cam, dyn = BallTracker(cfg), MOUNT.at((0, 0, 0)), BallDynamics(cfg)
    lamp = Detection(*cam.project(np.array((6, -2, 2.0)), 0.2)[0])
    s = np.array([[5.0, 2.0, 1.8, -0.5, -1.0, 1.0]])
    for i in range(60):
        tr.update(i / 30, cam, [lamp])
        assert not tr.ready
    for i in range(60, 85):          # and it doesn't hide a real one that comes past
        tr.update(i / 30, cam, [lamp, Detection(*cam.project(s[0, :3], R)[0])])
        s, _ = dyn.step(s, 1 / 30, False)
    assert tr.ready and np.linalg.norm(tr.x[:2] - s[0, :2]) < 0.5


def test_plan_reaches_a_stopped_ball_from_behind_it():
    p = plan(_rolling(5, 0, 0, 0), (2, 0, 0), 0.0, Config())
    assert p.mode == "chase" and p.heading == pytest.approx(0)
    assert p.ball == pytest.approx((5, 0))
    assert 2.0 < p.t < 4.0           # 2.45 m at 2 m/s, 1.5 m/s^2


def test_plan_faces_a_ball_coming_past():
    cfg = Config()                   # fast enough that driving at it would be too hard a hit
    cfg.dynamics.roll_decel_mps2 = 0.02
    path = BallDynamics(cfg).path(np.array([10, 0, R, -1.15, 0, 0]), True, 8, 0.04)
    p = plan(path, (3, 1.0, 0), 0.0, cfg)
    assert p.mode == "wait"
    assert abs(p.heading) < 0.01     # looking towards +x, at the incoming ball
    assert p.goal[0] < p.ball[0]


def test_plan_respects_court_and_player():
    cfg = Config()
    assert plan(_rolling(5, 0, 0, 0), (2, 0, 0), 0.0, cfg, player=(5.3, 0.3)) is None
    assert plan(_rolling(6, 0, 2.6, 0), (2, 0, 0), 0.0, cfg).mode == "pursue"
    cfg.nav.boundary = ((-2, -9), (14, -9), (14, 9), (-2, 9))
    # it looks like the ball is beyond the wall: go up to it
    assert plan(_rolling(20, 0, 0, 0), (2, 0, 0), 0.0, cfg).ball == pytest.approx((14, 0))


def test_closed_loop_collects_what_it_should():
    """On open ground, most balls end up in the pocket."""
    results = [run_shot(s) for s in range(8)]
    assert sum(r.outcome == "collected" for r in results) >= 7


def _searching(ball_path, seconds, people=()):
    """Drive a search in which no picture ever shows a ball. Returns it, and the poses."""
    cfg = Config()
    s, pose, trail = Search(cfg, Navigator(cfg)), np.zeros(3), []
    s.nav.people = list(people)
    s.remember(ball_path, 0.0)
    for i in range(int(seconds * 50)):
        t = i * 0.02
        if i % 3 == 0:
            s.looked(t, MOUNT.at(pose))
        v, w = s.drive(t, tuple(pose))
        pose += [v * np.cos(pose[2]) * 0.02, v * np.sin(pose[2]) * 0.02, w * 0.02]
        trail.append(pose.copy())
    return s, np.array(trail)


def test_search_goes_where_the_ball_was_heading_and_then_looks_elsewhere():
    s, trail = _searching(_rolling(3, 0, 2.0, 0), 60)
    assert trail[:750, 0].max() > 5                         # it rolled off along +x
    assert np.abs(np.diff(trail[:, 2])).sum() > 4 * np.pi   # then all round, and further out
    assert np.abs(trail[:, 1]).max() > 2


def test_search_steps_back_when_the_ball_must_be_at_its_feet():
    _, trail = _searching(_rolling(0.7, 0, 0.0, 0), 4)
    back = trail[:, 0] < -0.5
    assert back.any() and np.abs(trail[:back.argmax(), 2]).max() < 0.1   # before any turning


def test_search_does_not_cross_off_what_somebody_hides():
    def left(people):                # how likely the ball still is where it lay
        s, _ = _searching(_rolling(5, 0, 0.0, 0), 0.5, people)
        P = s.guesses(0.5)
        return s.w[np.linalg.norm(P - [5, 0], axis=1) < 0.5].sum()

    assert left([]) < 0.3
    assert left([Person(np.array([3.0, 0.0]), np.zeros(2), 0.0, 0.5)]) > 0.6


def test_somebody_who_left_the_picture_is_expected_to_walk_on():
    nav = Navigator(Config())
    nav.people = [Person(np.array([1.0, -3.0]), np.array([0.0, 1.0]), 0.0, 0.3)]
    assert nav.limit(0.1, (0, 0, 0), 2.0) > 1.0             # still well to the side
    assert nav.limit(2.5, (0, 0, 0), 2.0) < 0.5             # must be about here by now


def test_a_rebound_nobody_saw_is_searched_for_from_the_hoop_outwards():
    f = Fetcher(Config())
    f.released(0.0)
    pose = (15.0, 0.0, 0.0)
    f.command(3.0, pose)
    assert f.search.path is None                            # too early to give up on it
    f.command(5.0, pose)
    P = f.search.guesses(5.0) - RIM[:2]
    far = np.linalg.norm(P, axis=1)
    assert 4 < np.median(far) < 12 and (P[:, 0] > 0).mean() > 0.7


L_SHAPE = [[0, 0], [10, 0], [10, 10], [6, 10], [6, 4], [0, 4]]


def _along(scene, start, route):
    P = [np.asarray(start, float), *route]
    return min(scene.gaps(a, b).min() for a, b in zip(P, P[1:]))


def test_route_goes_round_a_bench_and_the_inner_corner_of_the_boundary():
    area_ = Area(L_SHAPE)
    lines = np.vstack([area_.lines(0.3), [[3, 0.5, 3, 3.5, 0.6]]])
    scene = Scene(area_, np.vstack([lines[:-1], [[3, 1.7, 3, 2.3, 0.6]]]))
    route = scene.route((1, 2), (8, 9))
    assert len(route) > 2 and _along(scene, (1, 2), route) >= -1e-9
    assert sum(np.linalg.norm(np.diff(np.vstack([(1, 2), route]), axis=0), axis=1)) < 11.5
    assert Scene(area_, lines).route((1, 2), (8, 9)) is None         # now it blocks the passage
    assert scene.route((1, 2), (3, 2)) is None                       # inside the bench
    assert scene.route((1, 2), (3, 8)) is None                       # outside the boundary


def test_plan_comes_from_the_free_side_of_a_post():
    cfg = Config()
    cfg.nav.fixed = [[4.5, 0, 0.15]]
    nav = Navigator(cfg)
    p = plan(_rolling(4.8, 0, 0, 0), (1, 0, 0), 0.0, cfg)            # ball right behind the post
    assert p is not None and p.goal[0] > 4.6
    assert nav.scene(0).free(p.goal)[0]


def test_people_are_placed_by_their_feet_and_kept_clear_of():
    cfg = Config()
    nav, cam = Navigator(cfg), MOUNT.at((0, 0, 0))
    for i in range(6):               # walks to the left at 1 m/s, 4 m ahead
        p = np.array([4.0, -1.0 + 0.2 * i])
        (u, foot, half), (_, head, _) = cam.project(np.array([[*p, 0], [*p, 1.7]]), 0.25)
        nav.see(0.2 * i, cam, [(u - half, head, u + half, foot)])
    assert len(nav.people) == 1
    assert nav.people[0].p == pytest.approx((4, 0), abs=0.15)
    assert nav.people[0].v[1] > 0.4
    assert nav.limit(1.0, (0, 0, 0), 2.0) > 1.8
    assert nav.limit(1.0, (2.6, 0, 0), 2.0) < 0.7
    nav.see(4.0, cam, [])            # looked again, nobody there
    assert not nav.people


def test_slow_beside_people_and_where_nobody_has_looked():
    nav, cam = Navigator(Config()), MOUNT.at((0, 0, 0))
    for i in range(3):
        nav.see(0.2 * i, cam, [])
    assert nav.limit(0.4, (0, 0, 0), 2.0) == 2.0
    assert nav.limit(0.4, (0, 0, 1.5), 2.0) <= 0.5                   # just turned that way
    nav.people = [Person(np.array([1.0, 0.9]), np.zeros(2), 0.4, 0.3)]
    assert nav.limit(0.4, (0, 0, 0), 2.0) < 0.5                      # not in the way, but one step off it
    nav.people[0].p = np.array([-1.0, 0.0])
    assert nav.limit(0.4, (0, 0, 0), 2.0) == 2.0                     # behind


def test_robot_stays_inside_an_odd_boundary():
    cfg = Config()
    cfg.nav.boundary, cfg.nav.fixed = [[-1, -5], [9, -5], [9, 0], [6, 1], [6, 6], [-1, 6]], []
    edge = Area(cfg.nav.boundary)
    for seed in (2, 5, 9):           # the ball leaves the area in all of these
        log = np.array(run_shot(seed, cfg=cfg, keep_log=True, t_max=15).log)
        assert edge.inside(log[:, 4:6]).all()


def test_boundary_page_saves_what_the_tracker_reads(tmp_path):
    path = tmp_path / "area.yaml"
    path.write_text("robot: {v_max: 1.0}\n")
    server = area.make_server(str(path), 0, "secret")
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_port}/"

    def call(where, data=None):
        try:
            with urllib.request.urlopen(url + where, data and json.dumps(data).encode()) as r:
                return r.status, r.read()
        except urllib.error.HTTPError as e:
            return e.code, e.read()

    try:
        assert call("")[0] == 403 and call("area?key=wrong", {"boundary": L_SHAPE})[0] == 403
        assert b"<svg" in call("?key=secret")[1]
        assert call("area?key=secret", {"boundary": L_SHAPE, "fixed": [[1, 1, 0.2]]})[0] == 200
        cfg = load_config(str(path))
        assert cfg.nav.boundary == L_SHAPE and cfg.nav.fixed == [[1, 1, 0.2]]
        assert cfg.robot.v_max == 1.0                                # the rest of the file is kept
        for bad in ([[0, 0], [5, 5], [5, 0], [0, 5]], [[0, 0], [1, 1]], [[0, 0], [1, 0], [1, 1]],
                    [[0, 0], [99, 0], [9, 9]], [[0, 0], ["x", 0], [9, 9]], 7):
            assert call("area?key=secret", {"boundary": bad})[0] == 400
        assert load_config(str(path)).nav.boundary == L_SHAPE
    finally:
        server.shutdown()
        server.server_close()


def test_odometry_pose_at_capture_time():
    odo = Odometry((1.0, 2.0, 0.0))
    for i in range(101):             # quarter circle to the left, radius 1 m, in 1 s
        a = i / 100 * np.pi / 2
        odo.update(5 + i / 100, 10 + a, 0.3 + a)
    assert odo.pose == pytest.approx((2.0, 3.0, np.pi / 2), abs=1e-3)
    assert odo.at(5.5) == pytest.approx((1 + np.sin(np.pi / 4), 3 - np.cos(np.pi / 4), np.pi / 4), abs=1e-3)
    assert odo.speed == pytest.approx(np.pi / 2, rel=1e-3)
    odo.reset((0, 0, 0))             # e.g. docked: the wheel counters carry on
    odo.update(6.1, 12, 2)
    odo.update(6.2, 13, 2)
    assert odo.pose == pytest.approx((1, 0, 0))


def _render(cam, p, bg):
    img = bg.copy()
    if cam.sees(p):                  # shaded ball
        u, v, r = cam.project(p, R)[0]
        c = (int(u * 16), int(v * 16))
        cv2.circle(img, c, int(r * 16), (18, 75, 205), -1, cv2.LINE_AA, 4)
        cv2.circle(img, (c[0], c[1] - int(r * 5)), int(r * 8), (35, 95, 235), -1, cv2.LINE_AA, 4)
    return img


def _background():
    rng = np.random.default_rng(3)
    bg = cv2.resize(rng.integers(90, 150, (54, 96, 3), np.uint8), CAM.size)
    bg[600:] = (92, 140, 190)        # wooden floor
    return bg


def _court_picture(cam, court, paint=(235, 235, 235)):
    """The floor with its lines, seen by cam. Slightly noisy."""
    v, u = np.mgrid[:cam.size[1], :cam.size[0]]
    rays = np.stack([(u - cam.cx) / cam.f, (v - cam.cy) / cam.f, np.ones(u.shape)], -1) @ cam.R
    down = rays[..., 2] < -0.02
    g = cam.pos[:2] - rays[down][:, :2] * (cam.pos[2] / rays[down][:, 2:])
    line = np.zeros(len(g), bool)
    for x0, y0, x1, y1 in court.lines:
        a, d = np.array([x0, y0]), np.array([x1 - x0, y1 - y0])
        s = np.clip((g - a) @ d / (d @ d), 0, 1)
        line |= np.linalg.norm(g - a - s[:, None] * d, axis=1) < court.line_m / 2
    img = np.full((*u.shape, 3), 150.0)
    img[down] = np.where(line[:, None], paint, (90, 130, 170))
    return np.clip(img + np.random.default_rng(0).normal(0, 4, img.shape), 0, 255).astype(np.uint8)


def test_court_lines_correct_the_pose_and_the_tilt():
    cfg = Config()
    cfg.court.arcs = []
    true = (6.0, 1.0, 2.6)
    loc = Locator(cfg)
    tilted = loc.camera(MOUNT, (0.004, -0.006))
    img = _court_picture(tilted.at(true), cfg.court)
    loc.P = np.diag([0.2, 0.2, 0.02, 0.006, 0.006]) ** 2
    odo = Odometry((6.2, 0.85, 2.62))
    odo.update(0.0, 3.0, 1.0)
    odo.update(0.1, 3.1, 1.0)                # moved on since the frame at t = 0
    assert loc.correct(0.0, img, MOUNT, odo)
    assert odo.at(0.0) == pytest.approx(true, abs=0.03)
    assert loc.tilt == pytest.approx((0.004, -0.006), abs=0.002)
    ahead = np.array(true[:2]) + 0.1 * np.array([np.cos(true[2]), np.sin(true[2])])
    assert odo.pose[:2] == pytest.approx(ahead, abs=0.03)


def test_one_line_corrects_only_across_it_and_no_line_changes_nothing():
    cfg = Config()
    cfg.court.lines, cfg.court.arcs = [[0.0, 0.0, 28.0, 0.0]], []
    true = (6.0, 1.0, -0.8)
    for paint in ((235, 235, 235), (90, 130, 170)):              # the second is the floor's own colour
        loc, odo = Locator(cfg), Odometry((6.15, 1.15, -0.8))
        loc.P = np.diag([0.2, 0.2, 0.005, 1e-4, 1e-4]) ** 2
        seen = loc.correct(0.0, _court_picture(MOUNT.at(true), cfg.court, paint), MOUNT, odo)
        assert seen == (paint[0] == 235)
        assert odo.pose[:2] == pytest.approx((6.15, 1.0 if seen else 1.15), abs=0.04)


def _thrower_picture(cam, dock):
    """The thrower's tags seen by cam, in front of a grey wall."""
    img = np.full((cam.size[1], cam.size[0]), 150, np.uint8)
    for i, world in dock.corners().items():
        tag = cv2.aruco.generateImageMarker(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11), i, 160)
        tag = cv2.copyMakeBorder(tag, 20, 20, 20, 20, cv2.BORDER_CONSTANT, value=255)
        H = cv2.getPerspectiveTransform(np.float32([[20, 20], [180, 20], [180, 180], [20, 180]]) - 0.5,
                                        np.float32(cam.project(np.array(world), 0.0)[:, :2]))
        cv2.warpPerspective(tag, H, cam.size, img, cv2.INTER_AREA, cv2.BORDER_TRANSPARENT)
    img = cv2.GaussianBlur(img, (3, 3), 0) + np.random.default_rng(0).normal(0, 3, img.shape)
    return cv2.cvtColor(np.clip(img, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)


def _with_thrower():
    cfg = Config()
    cfg.dock.at = [2.6, 3.6, 180.0]
    return cfg


def test_tags_on_the_thrower_correct_the_pose_and_find_it_from_nothing():
    cfg, true = _with_thrower(), (4.6, 3.9, 3.0)
    img = _thrower_picture(MOUNT.at(true), cfg.dock)
    for start, lost in (((4.7, 3.8, 3.03), False), ((0.0, 0.0, 0.0), True)):
        loc, odo = Locator(cfg), Odometry(start)
        loc.lost = lost
        assert loc.correct(0.0, img, MOUNT, odo) and not loc.lost
        assert odo.pose[:2] == pytest.approx(true[:2], abs=0.08)
        assert np.cos(odo.pose[2] - true[2]) > 0.9995
    loc, odo = Locator(cfg), Odometry((8.0, -2.0, 0.0))      # carried here, and it doesn't know
    for _ in range(8):
        loc.correct(0.0, img, MOUNT, odo)
    assert odo.pose[:2] == pytest.approx(true[:2], abs=0.08)


def test_a_small_tag_that_fits_two_ways_does_not_move_the_robot():
    cfg, true = _with_thrower(), (6.6, 3.8, 3.1)
    cfg.dock.tags = cfg.dock.tags[:1]
    corners = cfg.dock.corners()
    rng = np.random.default_rng(1)
    for _ in range(50):
        loc, odo = Locator(cfg), Odometry((0.0, 0.0, 0.0))
        loc.lost = True
        px = MOUNT.at(true).project(np.array(corners[0]), 0.0)[:, :2] + rng.normal(0, 0.4, (4, 2))
        if loc.see_tags(0.0, [(0, px)], MOUNT, odo):
            assert np.cos(odo.pose[2] - true[2]) > 0.9           # not the mirrored one


@pytest.mark.parametrize("seed", [2, 5, 7])
def test_whole_round_brings_the_ball_back(seed):
    r = run_shot(seed, cfg=_with_thrower(), walls=True, rounds=True, t_max=60)
    assert r.outcome == "returned" and r.drops == 1
    assert r.t_back - r.t_done < 20


def test_simulated_ball_gets_into_the_thrower_only_from_the_front():
    dock = _with_thrower().dock                                  # opening at x 2.6, the way in is -x
    for start, v, gets_in in (((3.2, 3.6, R), (-1.5, 0, 0), True), ((2.3, 3.6, 0.8), (-0.3, 0, -1.0), False),
                              ((2.2, 4.2, R), (-0.3, -1.0, 0), False)):
        ball = RealBall(Config(), start, v, (0, 0, 0), np.random.default_rng(0))
        ball.rolling = start[2] == R
        went_in = False
        for _ in range(500):
            ball.step()
            went_in = went_in or _into_dock(ball, dock)
        assert went_in == gets_in


def test_simulated_shooter_stays_out_of_the_way_and_kicks_the_ball_on():
    cfg = _with_thrower()
    for seed in range(300):
        x, y = random_shot(cfg, np.random.default_rng([seed, 1]))[1]
        assert not (0.6 < x < 5.6 and abs(y - 3.6) < 1.0)
    r = run_shot(453, cfg=cfg, walls=True, rounds=True)          # comes back to the shooter's feet
    assert r.kicks and r.outcome == "returned"


def test_waits_for_somebody_at_the_opening_and_tries_again_when_the_ball_stays():
    cfg = _with_thrower()
    robot, pose = Rounds(cfg), (4.4, 3.6, np.pi)
    robot.nav.people = [Person(np.array([2.9, 3.6]), np.zeros(2), 0.0, 0.3)]
    for k in range(100):
        robot.nav.people[0].t = k / 50
        v, w, roller = robot.run(k / 50, pose, True)
        assert roller == 1 and abs(w) < 0.5                      # holds on, faces the thrower
    robot = Rounds(cfg)
    pose = (3.65, 3.6, np.pi)
    assert robot.run(0.0, pose, True)[2] == -1 and robot.state == "drop"
    robot.run(1.0, pose, True)                                   # the roller didn't get it out
    assert robot.state in ("back", "bring", "drop")
    robot = Rounds(cfg)
    robot.run(0.0, pose, True)
    robot.run(1.0, pose, False)
    assert robot.state == "home"


def test_pipeline_looks_round_for_the_thrower_when_it_starts_anywhere():
    cfg = _with_thrower()
    cfg.detector.model = cfg.detector.obstacle_model = ""
    pipe, odo = RebounderPipeline(MOUNT, cfg), Odometry((0.0, 0.0, 0.0))
    pipe.locator.lost = True
    out = pipe.step(0.0, np.full((864, 1536, 3), 150, np.uint8), odo)
    assert out["robot"] is None and out["command"][0] == 0 and out["command"][1] > 0
    out = pipe.step(0.1, _thrower_picture(MOUNT.at((4.6, 3.9, 3.0)), cfg.dock), odo, holding=True)
    assert out["robot"][:2] == pytest.approx((4.6, 3.9), abs=0.08)
    assert out["state"] == "bring" and out["roller"] == 1


def test_fisheye_puts_people_beside_the_robot_where_they_stand():
    wc = WideConfig(use=True, yaw_deg=4.0, pitch_deg=-6.0, roll_deg=3.0, dist=(-0.02, 0.003, 0.0, 0.0))
    wide, pose = WideCamera(wc), (4.0, 1.0, 0.7)
    yaw, pitch, roll = np.radians([wc.yaw_deg, wc.pitch_deg, wc.roll_deg])
    ahead = np.array([np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), np.sin(pitch)])
    right = np.array([np.sin(yaw), -np.cos(yaw), 0.0])
    down = np.cross(ahead, right)
    right, down = np.cos(roll) * right + np.sin(roll) * down, np.cos(roll) * down - np.sin(roll) * right
    for bearing in (-85, -50, -10, 30, 89):
        a, d = np.radians(bearing), 2.5
        frame = np.zeros((wc.size[1], wc.size[0], 3), np.uint8)
        for z in np.linspace(0, 1.7, 400):                       # a white pole through a real lens
            for side in np.linspace(-0.1, 0.1, 9):
                ray = np.array([d * np.cos(a) - side * np.sin(a), d * np.sin(a) + side * np.cos(a), z - wc.z])
                x, y, f = ray @ right, ray @ down, ray @ ahead
                off = np.arctan2(np.hypot(x, y), f)
                r = wc.f * off * (1 + wc.dist[0] * off ** 2 + wc.dist[1] * off ** 4) / np.hypot(x, y)
                cv2.circle(frame, (int(wc.cx + r * x), int(wc.cy + r * y)), 2, (255, 255, 255), -1)
        x, y, w, h = cv2.boundingRect((wide.unroll(frame)[..., 0] > 100).astype(np.uint8))
        nav = Navigator(Config())
        for cam, boxes in wide.split([(x, y, x + w, y + h)]):
            nav.see(0.0, cam.at(pose), boxes)
        b = a + pose[2]
        at = np.array(pose[:2]) + wc.x * np.array([np.cos(pose[2]), np.sin(pose[2])]) + d * np.array([np.cos(b), np.sin(b)])
        assert len(nav.people) == 1 and np.linalg.norm(nav.people[0].p - at) < 0.1, bearing


def test_pipeline_uses_the_fisheye_for_people():
    cfg = Config()
    cfg.wide.use = True
    pipe = RebounderPipeline(MOUNT, cfg)
    pipe.obstacles = SimpleNamespace(detect=lambda im: [(100.0, 250.0, 180.0, 480.0)] if im.shape[1] == pipe.wide.size[0] else [])
    dark, wide = np.zeros((864, 1536, 3), np.uint8), np.zeros((972, 1296, 3), np.uint8)
    for k in range(4):
        out = pipe.step(k / 30, dark, Odometry((3.0, 0.0, 0.0)), wide=wide)
    assert len(out["in_the_way"]) == 1
    x, y = out["in_the_way"][0]
    assert y > 1.0 and abs(x - 3.0) < 1.0                        # to the left of the robot


def test_reverses_slowly_and_not_into_somebody_it_saw_behind():
    nav, pose = Navigator(Config()), (5.0, 0.0, 0.0)
    assert nav.limit(1.0, pose, -0.5) == -Config().nav.back_mps
    nav.people = [Person(np.array([3.0, 0.0]), np.array([1.2, 0.0]), 0.0, 0.3)]      # was coming closer
    assert nav.limit(1.0, pose, -0.5) == 0.0
    nav.people = [Person(np.array([6.0, 0.0]), np.zeros(2), 1.0, 0.3)]               # in front
    assert nav.limit(1.0, pose, -0.5) < 0.0


def _stands_at_a_ball(people=()):
    """The robot is 0.8 m from a ball that lies against a wall, and its map has the wall 0.3 m too close."""
    cfg = Config()
    cfg.nav.boundary, cfg.nav.fixed = [[0, -5], [9, -5], [9, 5], [0, 5]], [[4.0, 1.25, 6.0, 1.25, 0.25]]
    robot = Fetcher(cfg)
    ball, x, y, v, way = np.array([5.0, 1.15]), 5.0, 0.35, 0.0, np.pi / 2
    went = []
    for k in range(400):
        t = k / 50
        robot.tracker.x, robot.tracker.n = np.array([*ball, R, 0, 0, 0]), 99
        robot.tracker.t = robot.tracker.t_seen = t
        robot.tracker.loose = True
        robot.nav._views = [(t, way)] * 5
        robot.nav.people = [Person(np.array(p, float), np.zeros(2), t, 0.3) for p in people]
        if k % 5 == 0:
            robot.think(t, (x, y, way), v)
        v, _ = robot.command(t, (x, y, way))
        y += v / 50
        went.append(y)
    return ball[1] - np.array(went)


def test_creeps_up_to_a_ball_that_the_map_puts_inside_a_bench():
    apart = _stands_at_a_ball()
    assert apart.min() < Config().robot.mouth_m - 0.05       # far enough for the ball to be in the funnel
    assert apart.min() > 0.2                                 # and no further
    assert apart[-1] > apart.min() + 0.2                     # nothing in the pocket: back, for another look


def test_looks_at_the_thrower_when_a_ball_in_view_cannot_be_had():
    cfg = Config()
    cfg.dock.at = [2.6, 3.6, 180.0]
    robot = Rounds(cfg)
    robot.released(0.0)
    x, y, way = 9.0, 0.0, 0.0
    states = []
    for k in range(1000):
        t = k / 50
        robot.tracker.x, robot.tracker.n = np.array([10.0, 0.0, R, 0, 0, 0]), 99
        robot.tracker.t = robot.tracker.t_seen = t
        v, w, _ = robot.run(t, (x, y, way), False) if robot.state == "check" else (0.0, 0.0, 0)
        if robot.state == "fetch":
            robot.run(t, (x, y, way), False)
        way += w / 50
        x, y = x + v * np.cos(way) / 50, y + v * np.sin(way) / 50
        if robot.state != (states or [None])[-1]:
            states.append(robot.state)
            if len(states) == 3:
                break
    assert states == ["fetch", "check", "fetch"]
    assert np.hypot(*(robot.dock_point(2.0) - (x, y))) < 0.5     # in front of the tags
    assert abs(np.cos(way - np.pi) - 1) < 0.1                    # and facing them


def test_ball_and_people_move_along_when_the_pose_is_corrected():
    fetch = Fetcher(Config())
    fetch.tracker.x = np.array([3.0, 1.0, 0.12, 1.0, 0.0, 0.0])
    fetch.nav.people = [Person(np.array([2.0, 1.0]), np.zeros(2), 0.0, 0.3)]
    fetch.moved((1, 1, 0), (0, 1, np.pi / 2))
    assert fetch.tracker.x == pytest.approx([0, 3, 0.12, 0, 1, 0])
    assert fetch.nav.people[0].p == pytest.approx((0, 2))


def test_detector_while_driving_needs_no_motion():
    img = _render(CAM, [1.8, 0.4, R], _background())
    u, v, r = CAM.project(np.array([1.8, 0.4, R]), R)[0]
    img[int(v) - 2:int(v) + 2] = (18, 75, 205)       # an orange line runs behind it
    det = BallDetector(Config().detector)
    found = det.detect(img, CAM, parked=False)
    assert len(found) == 1
    assert (found[0].u, found[0].v) == pytest.approx((u, v), abs=2)
    assert found[0].r == pytest.approx(r, rel=0.15)


def test_network_finds_the_ball_and_nothing_else():
    """A Blender picture from the robot's camera; the network was trained on photos only."""
    img, net = cv2.imread(str(Path(__file__).parent / "data/robot_view.jpg")), BallNet(Config().detector)
    cam = MOUNT.at((2.99957, 2.38742, -2.27497))     # where the picture was rendered from
    u, v, r = cam.project(np.array([1.46560, 0.04835, R]), R)[0]
    for expect in (None, (u + 30, v - 20, r), (u, v, 4 * r)):    # whole frame, window, shrunk window
        found = net.detect(img, cam, expect)
        assert len(found) == 1
        assert (found[0].u, found[0].v) == pytest.approx((u, v), abs=6)
        assert found[0].r == pytest.approx(r, rel=0.15)


def test_replay_of_a_drive_uses_the_odometry_log(tmp_path, capsys):
    """The ball lies still while the robot drives at it: the output must say so."""
    save_camera(MOUNT, str(tmp_path / "front.yaml"))
    (tmp_path / "c.yaml").write_text("detector: {model: ''}")
    video = cv2.VideoWriter(str(tmp_path / "run.avi"), cv2.VideoWriter_fourcc(*"MJPG"), 30, CAM.size)
    ball, bg, log = np.array([6.0, 0.3, R]), _background(), []
    for i in range(40):
        d = 0.8 * i / 30
        video.write(_render(MOUNT.at((2 + d, 0, 0)), ball, np.roll(bg, 3 * i, axis=1)))
        log.append(f"{i / 30:.4f},{7 + d:.4f},45")
    video.release()
    (tmp_path / "run.csv").write_text("\n".join(log))
    main(["track", str(tmp_path / "front.yaml"), "--robot", "2", "0", "0", "--config", str(tmp_path / "c.yaml"),
          "--video", str(tmp_path / "run.avi"), "--odometry", str(tmp_path / "run.csv")])
    last = json.loads(capsys.readouterr().out.splitlines()[-1])
    assert last["ball"][:2] == pytest.approx((6.0, 0.3), abs=0.3)
    assert np.hypot(*last["ball"][3:5]) < 0.3
    assert last["command"][0] > 0.5


@pytest.mark.parametrize("speed", [0.0, 0.8])
def test_video_to_plan(speed):
    """Rendered frames through the real detector, tracker and planner, parked and driving."""
    cfg, bg = Config(), _background()
    cfg.detector.model = ""          # colour only; flat discs are not what the network knows
    ball = RealBall(cfg, [1.9, 0.2, 3.1], [1.0, 0.4, 0.5], [0, 0, 0], np.random.default_rng(1))
    pipe, odo = RebounderPipeline(MOUNT, cfg), Odometry(HOME)
    errors, plans = [], []
    for i in range(75):
        x, y, th = HOME
        d = speed * i / 30
        pose = (x + d * np.cos(th), y + d * np.sin(th), th)
        cam = MOUNT.at(pose)
        # everything moves in the picture when the robot does
        odo.update(i / 30, d, 0.0)
        out = pipe.step(i / 30, _render(cam, ball.p, np.roll(bg, int(20 * d), axis=1)), odo)
        if out["ball"] and cam.sees(ball.p):
            errors.append(np.linalg.norm(np.array(out["ball"][:3]) - ball.p))
        plans.append(out["plan"])
        for _ in range(17):
            ball.step()
    assert len(errors) > (30 if speed == 0 else 15)      # driving at it, it leaves the view
    assert np.median(errors) < 0.25
    assert any(plans)
