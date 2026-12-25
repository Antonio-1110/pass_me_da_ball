"""
Keep a game in the picture by turning the camera.

    # live: one JSON line about 30 times a second, also sent to the motor's controller
    python -m streamcam.app live --camera 0 [--udp 192.168.1.50:5006] [--config my.yaml]

    # try it without a motor: film a game with a camera that stands still and
    # sees the whole court, and get the video that the turning camera would make
    python -m streamcam.app try game.mp4 --wide-hfov 110 -o out.mp4

Each line: {"t": 12.3, "speed_dps": -14.2, "turning": true, "pan_deg": 8.1,
"aim_deg": -3.0, "why": "ball"}. speed_dps is all a motor needs: turn at this
speed until the next line, + is to the right. The motor side must stop by
itself when no line has come for 0.5 s.
"""

from __future__ import annotations

import argparse
import json
import socket
import threading
import time
from dataclasses import asdict

import cv2
import numpy as np

from .camera import StreamCamera
from .config import Config, load_config
from .director import Command
from .view import View

RATE = 30.0


def line(cmd: Command) -> str:
    return json.dumps({k: round(v, 2) if isinstance(v, float) else v for k, v in asdict(cmd).items()})


def live(cfg: Config, index: int, udp: str = "") -> None:
    from passer.config import CameraConfig
    from passer.vision.camera import CameraThread, make_camera_source

    sock, to = socket.socket(socket.AF_INET, socket.SOCK_DGRAM), None
    if udp:
        host, port = udp.rsplit(":", 1)
        to = (host, int(port))
    stream = StreamCamera(cfg)
    source = CameraThread(make_camera_source(CameraConfig(index=index, main_size=tuple(cfg.view.size),
                                                           opencv_set_size=True)))
    failed: list = []

    def look() -> None:
        last = 0
        try:
            while source.running:
                pair = source.get(last)
                if pair is None:
                    continue
                last = pair.frame_id
                h, w = pair.main.shape[:2]
                if (w, h) != tuple(cfg.view.size):
                    raise RuntimeError(f"the camera gives {w} x {h} pictures: put that in view.size")
                stream.see(pair.timestamp - cfg.view.delay_s, pair.main)
        except Exception as e:                        # noqa: BLE001  the motor has to be stopped
            failed.append(e)

    def send(cmd: Command) -> None:
        text = line(cmd)
        print(text, flush=True)
        if to:
            sock.sendto(text.encode(), to)

    source.start()
    threading.Thread(target=look, daemon=True).start()
    cmd = None
    try:
        while source.running and not failed:
            cmd = stream.control(time.monotonic())
            send(cmd)
            time.sleep(1 / RATE)
    except KeyboardInterrupt:
        pass
    finally:
        if cmd is not None:
            cmd.speed_dps, cmd.turning, cmd.why = 0.0, False, "nothing"
            send(cmd)
        source.stop()
    if failed:
        raise failed[0]


def draw(picture: np.ndarray, cmd: Command) -> np.ndarray:
    """A bar with the speed under the picture."""
    h, w = picture.shape[:2]
    s = h / 540
    y, mid = int(h - 20 * s), int(0.75 * w)
    cv2.rectangle(picture, (0, int(h - 40 * s)), (w, h), (25, 25, 25), -1)
    cv2.putText(picture, f"turn {cmd.speed_dps:+5.1f} deg/s   {cmd.why}", (int(12 * s), int(h - 12 * s)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7 * s, (255, 255, 255), max(1, round(s)), cv2.LINE_AA)
    cv2.arrowedLine(picture, (mid, y), (mid + int(2 * s * cmd.speed_dps), y), (0, 220, 120), max(2, int(5 * s)))
    return picture


def try_on(cfg: Config, path: str, wide_hfov: float, out: str, looks: float = 10.0, bar: bool = True,
           stream=None) -> list:
    """The turning camera's picture, cut out of a wide one. The motor is taken to do as it is told."""
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    half = wide_hfov / 2 - cfg.view.hfov_deg / 2       # no further than the wide picture goes
    if half <= 0:
        raise ValueError("the wide picture has to be wider than view.hfov_deg")
    cfg.motor.min_deg, cfg.motor.max_deg = max(cfg.motor.min_deg, -half), min(cfg.motor.max_deg, half)
    stream = stream or StreamCamera(cfg)
    view = View(cfg.view)
    video = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*"mp4v"), fps, tuple(cfg.view.size))
    done, i, t_look = [], 0, 0.0
    while True:
        ok, wide = cap.read()
        if not ok:
            break
        t = i / fps
        cmd = stream.control(t)
        picture = view.cut(wide, wide_hfov, cmd.pan_deg)
        if t >= t_look:
            stream.see(t, picture)
            t_look += 1 / looks
        done.append(cmd)
        video.write(draw(picture, cmd) if bar else picture)
        i += 1
    cap.release()
    video.release()
    return done


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("live")
    a.add_argument("--camera", type=int, default=0)
    a.add_argument("--udp", default="", metavar="HOST:PORT")
    a.add_argument("--config")
    b = sub.add_parser("try")
    b.add_argument("video")
    b.add_argument("--wide-hfov", type=float, required=True, help="how much the filming camera sees, side to side, in degrees")
    b.add_argument("-o", "--out", default="out.mp4")
    b.add_argument("--no-bar", action="store_true")
    b.add_argument("--config")
    args = ap.parse_args()
    cfg = load_config(args.config)
    if args.cmd == "live":
        live(cfg, args.camera, args.udp)
    else:
        for c in try_on(cfg, args.video, args.wide_hfov, args.out, bar=not args.no_bar):
            print(line(c))


if __name__ == "__main__":
    main()
