import json

import cv2
import numpy as np
import pytest

from rebounder.app import RebounderPipeline, calibrate, load_camera, main
from rebounder.config import RIM, Config
from rebounder.dynamics import BallDynamics
from rebounder.geometry import Camera
from rebounder.intercept import plan
from rebounder.sim import STATION, random_shot, run_shot
from rebounder.tracker import BallTracker, Detection

R = 0.12


def test_projection_round_trip():
    cam = Camera.looking_at(*STATION)
    p = np.array([3.0, 0.5, 1.0])
    u, v, r = cam.project(p, R)[0]
    assert cam.sees(p)
    assert cam.locate(u, v, r, R) == pytest.approx(p, abs=1e-6)
    left, right = cam.project(np.array([[2.0, 0, 1], [4.0, 0, 1]]), R)[:, 0]
    assert left > right              # from +y looking to -y, +x is on the left


def test_calibration_recovers_the_camera(tmp_path):
    true = Camera.looking_at(*STATION)
    world = [[1.2, .9, 3.95], [1.2, -.9, 3.95], [1.2, .9, 2.9], [1.2, -.9, 2.9],
             list(RIM), [5.8, 2.45, 0], [5.8, -2.45, 0], [0, -2.45, 0]]
    rng = np.random.default_rng(0)
    px = true.project(np.array(world), R)[:, :2] + rng.normal(0, 1.0, (len(world), 2))
    f = tmp_path / "l.yaml"
    f.write_text(json.dumps({"size": [1536, 864], "hfov_deg": 102, "points": [
        {"world": w, "pixel": p.tolist()} for w, p in zip(world, px)]}))
    calibrate(str(f), str(tmp_path / "cam.yaml"))
    cam = load_camera(str(tmp_path / "cam.yaml"))
    assert cam.pos == pytest.approx(true.pos, abs=0.1)
    assert cam.project(np.array([3., 0, 0.12]), R)[0] == pytest.approx(
        true.project(np.array([3., 0, 0.12]), R)[0], abs=4)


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
    tr, truth = _track([Camera.looking_at(*STATION)])
    assert tr.ready
    assert np.linalg.norm(tr.x[:3] - truth[:3]) < 0.25    # 5 m away; mostly range error
    assert np.linalg.norm(tr.x[3:] - truth[3:]) < 0.6


def test_deflection_is_relearned():
    tr, truth = _track([Camera.looking_at(*STATION)], 0.9, deflect_at=0.4)
    assert tr.ready
    assert np.linalg.norm(tr.x[:3] - truth[:3]) < 0.25
    error = np.abs(tr.x[3:] - truth[3:])
    assert max(error[0], error[2]) < 0.4     # across the view: good within half a second
    assert error[1] < 1.5                    # along it (y here): one camera needs longer


def test_false_detections_do_not_move_the_track():
    tr, truth = _track([Camera.looking_at(*STATION)])
    before = tr.x.copy()
    cam = Camera.looking_at(*STATION)
    tr.update(tr.t, cam, [Detection(50, 50, 30)])
    tr.update(tr.t, cam, [Detection(1400, 800, 5)])
    assert tr.x == pytest.approx(before)


def _rolling(x, y, vx, vy):
    return BallDynamics(Config()).path(np.array([x, y, R, vx, vy, 0]), True, 8, 0.04)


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
    assert plan(_rolling(5, 0, 0, 0), (2, 0, 0), 0.0, cfg, player=(5.5, 0.5)) is None
    assert plan(_rolling(20, 0, 0, 0), (2, 0, 0), 0.0, cfg) is None
    assert plan(_rolling(6, 0, 2.6, 0), (2, 0, 0), 0.0, cfg).mode == "pursue"


def test_closed_loop_collects_what_it_should():
    """With a barrier around the court most balls end up in the pocket."""
    results = [run_shot(s, barrier=True) for s in range(8)]
    assert sum(r.outcome == "collected" for r in results) >= 6


def _render(cam, p, bg):
    img = bg.copy()
    if p[0] < 90:                    # shaded ball
        u, v, r = cam.project(p, R)[0]
        c = (int(u * 16), int(v * 16))
        cv2.circle(img, c, int(r * 16), (30, 95, 215), -1, cv2.LINE_AA, 4)
        cv2.circle(img, (c[0], c[1] - int(r * 5)), int(r * 8), (50, 125, 240), -1, cv2.LINE_AA, 4)
    return img


def test_video_to_plan(tmp_path):
    """Rendered frames through the real detector, tracker and planner."""
    cfg = Config()
    cam = Camera.looking_at(*STATION)
    rng = np.random.default_rng(3)
    bg = cv2.resize(rng.integers(90, 150, (54, 96, 3), np.uint8), cam.size)
    ball, _ = random_shot(cfg, np.random.default_rng([3, 1]))
    pipe = RebounderPipeline(cam, cfg, (3.2, 3.0, -1.9))
    errors, plans = [], []
    for i in range(240):
        frame = _render(cam, ball.p, bg)
        frame = cv2.add(frame, rng.integers(0, 6, frame.shape, np.uint8))
        out = pipe.step(i / 60, frame)
        if out["ball"] and cam.sees(ball.p):
            errors.append(np.linalg.norm(np.array(out["ball"][:3]) - ball.p))
        plans.append(out["plan"])
        for _ in range(8):
            ball.step()
    assert len(errors) > 100
    assert np.median(errors) < 0.25
    assert any(plans)
