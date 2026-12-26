"""
Track a real ball with the robot's front camera and say where to meet it.

    # 1. calibrate the camera mount: park the robot at a known spot, list known
    #    court points and where they appear in the image
    python -m rebounder.app calibrate landmarks.yaml -o front.yaml
    # 2. replay a recording (every frame, in order), or run live, robot parked
    python -m rebounder.app track front.yaml --video shot.mp4 [--show out.mp4]
    python -m rebounder.app track front.yaml --passer-config configs/rpi.yaml --udp 127.0.0.1:5005

landmarks.yaml:
    robot: [3.2, 3.0, -118]       # axle x, y (m) and heading (deg) while taking the picture
    size: [1536, 864]
    hfov_deg: 102
    dist: [0, 0, 0, 0]            # OpenCV k1 k2 p1 p2; measure with a chessboard
    points:                       # world metres -> pixel, 6 or more, not all on the floor
      - {world: [1.2,  0.9, 3.95], pixel: [812, 140]}   # board top corner

    # 3. the same for a recording made while driving, with the wheel and gyro log
    python -m rebounder.app track front.yaml --robot 3.2 3.0 -118 --video run.mp4 --odometry run.csv

run.csv has one line per reading, no header: seconds since the first frame,
metres travelled (mean of both wheels), gyro heading in degrees (+ is left).

    # 4. with the fisheye for people beside the robot (wide.use: true in my.yaml),
    #    recorded together with the front camera, frame by frame
    python -m rebounder.app track front.yaml --config my.yaml --video shot.mp4 --wide-video wide.mp4 ...

Each output line is JSON: the ball, the plan, and the wheel command. This only
prints and sends; nothing here drives a motor.
"""

from __future__ import annotations

import argparse
import json
import math
import socket
from typing import Iterator, Optional, Tuple

import cv2
import numpy as np
import yaml

from .area import check
from .config import load_config
from .detector import ObstacleNet, make_detector
from .deliver import Rounds
from .fetch import Fetcher
from .geometry import Camera
from .locate import Locator
from .odometry import Odometry
from .wide import WideCamera


def save_camera(cam: Camera, path: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump({"f": cam.f, "cx": cam.cx, "cy": cam.cy, "R": cam.R.tolist(),
                        "pos": [float(p) for p in cam.pos], "size": list(cam.size),
                        "dist": [float(d) for d in cam.dist]}, f)


def load_camera(path: str) -> Camera:
    with open(path, encoding="utf-8") as f:
        d = yaml.safe_load(f)
    return Camera(d["f"], d["cx"], d["cy"], np.array(d["R"]), np.array(d["pos"]),
                  tuple(d["size"]), tuple(d["dist"]))


def calibrate(src: str, dst: str) -> Camera:
    with open(src, encoding="utf-8") as f:
        d = yaml.safe_load(f)
    x, y, deg = d["robot"]
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    # court -> robot frame, so the result is the camera's place on the robot
    world = [[c * (p["world"][0] - x) + s * (p["world"][1] - y),
              -s * (p["world"][0] - x) + c * (p["world"][1] - y), p["world"][2]]
             for p in d["points"]]
    pixels = [p["pixel"] for p in d["points"]]
    cam = Camera.from_landmarks(world, pixels, d["hfov_deg"], d["size"],
                                d.get("dist", (0, 0, 0, 0)))
    for p, e in zip(d["points"], cam.reprojection_error(world, pixels)):
        print(f"  {p['world']}: {e:5.1f} px off")
    print(f"camera is {cam.pos[0]:.2f} m ahead of the axle, {cam.pos[1]:.2f} m left, "
          f"{cam.pos[2]:.2f} m up (check this with a tape measure)")
    save_camera(cam, dst)
    return cam


def video_frames(path: str) -> Iterator[Tuple[float, np.ndarray]]:
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    i = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            cap.release()
            return
        yield i / fps, frame
        i += 1


def camera_frames(passer_config: str) -> Iterator[Tuple[float, np.ndarray]]:
    from passer.config import load_config as load_passer
    from passer.vision.camera import CameraThread, make_camera_source

    cam = CameraThread(make_camera_source(load_passer(passer_config).camera)).start()
    last = 0
    try:
        while cam.running:
            pair = cam.get(last)
            if pair is not None:
                last = pair.frame_id
                yield pair.timestamp, pair.main
    finally:
        cam.stop()


class RebounderPipeline:
    """Frame and robot pose in, ball estimate and robot plan out."""

    LOOK_W = 0.8                     # rad/s; faster smears the tags

    def __init__(self, mount: Camera, cfg):
        self.mount, self.cfg = mount, cfg
        self.det = make_detector(cfg.detector)
        self.obstacles = ObstacleNet(cfg.detector) if cfg.detector.obstacle_model else None
        self.wide = WideCamera(cfg.wide) if cfg.wide.use else None
        self._frames = 0
        self.fetch = Rounds(cfg) if cfg.dock.at else Fetcher(cfg)     # with a thrower: bring it back, too
        self.locator = Locator(cfg)
        self._last_pose = None

    def step(self, t: float, frame: np.ndarray, odo: Odometry, holding: bool = False,
             wide: Optional[np.ndarray] = None) -> dict:
        """
        t: when the frame was CAPTURED. odo gets corrected if court lines or the thrower's tags
        are in view. holding: a ball is in the pocket. wide: the fisheye's picture from the same time.
        """
        if self.locator.lost and not self.locator.correct(t, frame, self.mount, odo):
            return {"t": round(t, 3), "robot": None, "detections": 0, "ball": None, "plan": None,
                    "in_the_way": [], "command": [0.0, self.LOOK_W]}      # look round for the thrower
        fetch, tr, pose = self.fetch, self.fetch.tracker, odo.at(t)
        parked = self._last_pose is not None and np.allclose(pose, self._last_pose, atol=1e-3)
        if self._frames % self.cfg.court.every == 0 and self.locator.correct(t, frame, self.mount, odo):
            fetch.moved(pose, odo.at(t))
            pose = odo.at(t)
        speed, cam = odo.speed, self.locator.camera(self.mount).at(pose)
        self._last_pose = tuple(pose)
        dets = self.det.detect(frame, cam, tr.expect(t, cam), parked)
        fetch.see(t, cam, dets)
        every = max(self.cfg.detector.obstacle_every, 2 if self.wide else 1)
        if self.obstacles and self._frames % every == 0:
            fetch.nav.see(t, cam, self.obstacles.detect(frame))
        elif self.obstacles and self.wide and wide is not None and \
                (self._frames + every // 2) % every == 0:          # in turn, never both in one frame
            for side, boxes in self.wide.split(self.obstacles.detect(self.wide.unroll(wide))):
                fetch.nav.see(t, side.at(pose), boxes)
        self._frames += 1
        fetch.think(t, pose, speed)
        v, w, *roller = fetch.run(t, pose, holding) if self.cfg.dock.at else fetch.command(t, pose)
        out = {"t": round(t, 3), "robot": [round(float(q), 3) for q in pose], "detections": len(dets), "ball": None, "plan": None,
               "in_the_way": [[round(float(x), 2) for x in q.p] for q in fetch.nav.people],
               "command": [round(float(v), 3), round(float(w), 3)]}
        if roller:
            out["state"], out["roller"] = fetch.state, roller[0]
        if tr.ready:
            out["ball"] = [round(float(q), 3) for q in tr.x]
        p = fetch.plan
        if p is not None:
            out["plan"] = {"mode": p.mode, "in_s": round(p.t, 2),
                           "meet": [round(float(q), 2) for q in p.ball],
                           "robot": [*(round(float(q), 2) for q in p.goal), round(p.heading, 3)],
                           "speed": round(p.speed, 2)}
        return out


def annotate(frame: np.ndarray, out: dict, cam: Camera, radius: float) -> np.ndarray:
    img = frame.copy()
    if out["ball"]:
        u, v, r = cam.project(np.array(out["ball"][:3]), radius)[0]
        cv2.circle(img, (int(u), int(v)), int(r) + 4, (0, 255, 0), 2)
        cv2.putText(img, "x %.1f y %.1f z %.1f m" % tuple(out["ball"][:3]), (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    if out["plan"]:
        u, v, _ = cam.project(np.array([*out["plan"]["meet"], 0.0]), radius)[0]
        cv2.drawMarker(img, (int(u), int(v)), (255, 0, 255), cv2.MARKER_TILTED_CROSS, 30, 3)
        cv2.putText(img, f"{out['plan']['mode']} in {out['plan']['in_s']:.1f} s", (20, 80),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 255), 2)
    return img


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("calibrate")
    c.add_argument("landmarks")
    c.add_argument("-o", "--out", required=True)
    r = sub.add_parser("track")
    r.add_argument("camera", help="file written by calibrate")
    src = r.add_mutually_exclusive_group(required=True)
    src.add_argument("--video")
    src.add_argument("--passer-config", help="live, using this file's camera section")
    r.add_argument("--wide-video", help="the fisheye's recording, as many frames as --video")
    r.add_argument("--config", help="YAML with values that differ from rebounder/config.py")
    r.add_argument("--area", help="boundary and obstacles drawn with python -m rebounder.area")
    r.add_argument("--robot", type=float, nargs=3, metavar=("X", "Y", "DEG"),
                   help="where the robot is at the start. Not needed with a thrower (dock) in --config")
    r.add_argument("--odometry", help="CSV recorded with the video, see above")
    r.add_argument("--udp", help="host:port to send each line to")
    r.add_argument("--show", help="write an annotated video here")
    a = ap.parse_args(argv)
    if a.cmd == "calibrate":
        calibrate(a.landmarks, a.out)
        return

    cfg, cam = load_config(a.config, a.area), load_camera(a.camera)
    check(cfg.nav.boundary, cfg.nav.fixed)
    if a.odometry and not a.video:
        raise SystemExit("--odometry goes with --video")
    if a.wide_video and not (a.video and cfg.wide.use):
        raise SystemExit("--wide-video goes with --video and wide.use: true in --config")
    if not a.robot and not cfg.dock.at:
        raise SystemExit("say where the robot is with --robot, or where the thrower is with dock in --config")
    x, y, deg = a.robot or (0.0, 0.0, 0.0)
    odo = Odometry((x, y, math.radians(deg)))
    readings = np.loadtxt(a.odometry, delimiter=",", ndmin=2).tolist() if a.odometry else []
    pipe = RebounderPipeline(cam, cfg)
    pipe.locator.lost = not a.robot
    sock = addr = writer = None
    if a.udp:
        host, port = a.udp.rsplit(":", 1)
        sock, addr = socket.socket(socket.AF_INET, socket.SOCK_DGRAM), (host, int(port))
    wides = video_frames(a.wide_video) if a.wide_video else None
    for t, frame in video_frames(a.video) if a.video else camera_frames(a.passer_config):
        if (frame.shape[1], frame.shape[0]) != tuple(cam.size):
            raise SystemExit(f"frames are {frame.shape[1]}x{frame.shape[0]} but the camera was "
                             f"calibrated at {cam.size[0]}x{cam.size[1]}")
        while readings and odo.time <= t:     # up to the first reading after the frame
            rt, dist, deg = readings.pop(0)
            odo.update(rt, dist, math.radians(deg))
        wide = next(wides, (t, None))[1] if wides else None
        if wide is not None and (wide.shape[1], wide.shape[0]) != tuple(cfg.wide.size):
            raise SystemExit(f"the fisheye's frames are {wide.shape[1]}x{wide.shape[0]}, wide.size in the config is not")
        out = pipe.step(t, frame, odo, wide=wide)
        line = json.dumps(out)
        print(line, flush=True)
        if sock:
            sock.sendto(line.encode(), addr)
        if a.show:
            if writer is None:
                writer = cv2.VideoWriter(a.show, cv2.VideoWriter_fourcc(*"mp4v"), 30, cam.size)
            writer.write(annotate(frame, out, cam.at(out["robot"]), cfg.ball.diameter_m / 2) if out["robot"] else frame)
    if writer:
        writer.release()


if __name__ == "__main__":
    main()
