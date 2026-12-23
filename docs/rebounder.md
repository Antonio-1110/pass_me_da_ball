# Rebound tracking and interception

`rebounder/` finds a loose ball with the robot's own front camera, predicts its flight, bounces and roll, and
works out where the rebound robot should meet it. If that fails, it keeps going after the
ball until it has it. It is separate from
`passer/` (it reuses its ball physics and camera classes) because it will run
for a different machine.

**Status: tested in simulation, on rendered pictures, and (the ball detector only) on public
photos.** It has never seen video from the real court, and the robot does not exist yet. There is no motor driver:
the app prints and sends the plan, nothing more.

```text
 camera frame ─► detector ─► tracker (3-D position, velocity) ─► predicted path ─► planner ─► wheel command
                 trained     cubature Kalman filter,             flight, bounces,   wait / chase /
                 network     court frame, using the              rolling            pursue, or search
                             robot's pose per frame                                 if out of sight
                                      ▲
                 wheel encoders, gyro ─► odometry
```

| File | What it does |
|---|---|
| `config.py` | Every tunable. Values marked ASSUMED need measuring |
| `geometry.py` | The camera on its mast: place on the robot, projection, calibration |
| `detector.py` | Ball in a frame: a trained network, or by colour and shape |
| `ball_nano.onnx` | The network's weights (3.6 MB) |
| `odometry.py` | Robot pose at the moment a frame was captured |
| `dynamics.py` | Ball motion: drag, floor bounce, rolling |
| `tracker.py` | 3-D state from pixels. Relearns the velocity when the ball hits something |
| `intercept.py` | Earliest reachable meeting point, wheel commands to get there, search when the ball is out of sight |
| `fetch.py` | Puts those together for one ball. The simulator and the app both run this |
| `sim.py`, `evaluate.py` | Simulated shots, rim, cameras and robot; comparison table |
| `app.py` | Calibrate a camera, then track from a video or live |

World frame: origin on the baseline under the middle of the backboard, +x into
the court, +y to the left when looking into the court, z up, metres.

## "Intercept" means meeting it low

The robot's pocket is on the floor and its roller clears 0.22 m, so it cannot
take a ball out of the air. The planner uses the prediction to drive off while
the ball is still bouncing, and to be there when it first gets low enough:

- **wait**: get in front, turn to face the ball, let it roll in
- **chase**: drive through it, slightly faster than it rolls
- **pursue**: it can't be caught yet, so head for the point the robot is least late for

A miss does not end the attempt. The plan is redone ten times a second, so the robot follows
a ball it cannot catch and takes it once it has slowed down. If it loses sight of the ball it
drives to where the ball should be, turns all the way round, and then widens the search. If it
never saw the ball at all, it starts looking 4 s after the shot.

`planner.x_range` and `y_range` say how far it may go. The default is about 35 m from the
hoop, which is no real limit: **set them to your walls, or to where a road or steps begin.**
It does not avoid obstacles. The hoop's post, benches and people are not in the plan.

It will not collect a ball within 1.5 m of the player if it is told where the
player is (`player=`). `app.py` does not pass that yet.

## What the robot's camera sees

The design's Camera Module 3 Wide, level, 0.62 m up. Parked at (3.2, 3.0) facing the
hoop it does **not** see the shot: the ball comes into view on its way down, a little
below the rim. Tilting the camera 10 degrees up or down, or waiting nearer the middle, made no clear
difference in simulation (80 shots each). Tilting it 20 degrees up was much worse, because
the floor in front of the robot drops out of view.

## Simulation results

The same 100 shots from 4 to 7.2 m in every row, robot camera only, robot at 2 m/s and 1.5 m/s²:

| Floor | Robot strategy | Fetched | Median time from rebound | 90% within |
|---|---|---|---|---|
| open ground, no edges | wait until the ball is under 1 m/s | 95 | 14.8 s | 23.1 s |
| open ground, no edges | predict | 97 | 9.1 s | 15.0 s |
| open ground, no edges | predict, robot at 3 m/s and 2 m/s² | 97 | 6.6 s | 11.3 s |
| hall, walls 2 m outside the court | wait | 96 | 10.5 s | 18.3 s |
| hall, walls 2 m outside the court | predict | 97 | 8.0 s | 12.8 s |

In the predict rows the other 3 balls ended at the player's feet or next to them, where the robot leaves
them alone. Differences of a few shots are noise.

- An earlier version gave up on every ball that left a 15 x 18 m area, and fetched 42.
- The simulated ball is not the one the tracker assumes: it spins, and its bounce, drag,
  grip and rolling friction are random for each shot. The camera is off by about 0.3° and
  2 cm, shakes while driving, and misses 8% of frames.
- The robot does not know its true position. It starts about 2 cm and 0.7° off, its wheels are
  about 1% off in size, and its gyro is about 0.5% off in scale and creeps about 0.1° per second.
  Wheel slip is not simulated.
- How far real rebounds roll has not been checked, and the time to fetch depends on it.

Reproduce: `python -m rebounder.evaluate` (add `--walls`, `--config`).

## Finding the ball in real photos

There is no footage from the project's own camera yet, so the detector was tested on public photos:
basketball pictures from Open Images. Training used 438 photos. The test used 553 others, by
photographers who are not in the training set. Each photo was scaled so the ball has the size below,
and a 416 px window around it was searched. Partly hidden and cut-off balls were not counted.

| Ball in the picture (width) | Balls tested | Found by colour | Found by the network | False finds per window, colour | network |
|---|---|---|---|---|---|
| 12 px (12 m away) | 230 | 22% | 80% | 0.8 | 0.17 |
| 20 px (7 m) | 227 | 47% | 91% | 2.0 | 0.07 |
| 30 px (5 m) | 220 | 42% | 94% | 3.5 | 0.06 |
| 50 px (3 m) | 194 | 36% | 97% | 4.4 | 0.08 |
| 100 px (1.5 m) | 109 | 39% | 100% | 3.3 | 0.06 |

Colour fails because real balls are brown, dark red or striped as often as orange, and so are floors,
hands and shirts. The colour detector is still there (`detector.model: ""`) as the fast option.
These photos are mostly sharp and taken by people standing up; the robot looks up from 0.62 m.

The network is YOLOX-Nano (Apache-2.0), pretrained on COCO, retrained for 2500 steps of 16 crops.
Photos: Open Images, CC BY 2.0, annotations CC BY 4.0, by Google. None are in this repository.

## Test on rendered pictures

15 stills and one complete missed shot (192 frames) were rendered in Blender from the robot's camera, in the
project's gym scene. The network was not trained on any of them.

| | Colour | Network |
|---|---|---|
| Shot: found, of 129 frames with the ball in view | 120 | 129 |
| Shot: false finds per frame | 4.6 | 0.01 |
| Shot: floor-plan position error, median / 90% | 10 / 23 cm | 5 / 9 cm |

This replays frames rendered along the path the robot took when it steered by colour; it collected that
ball 5.4 s after the rebound. The closed loop was not rendered again with the network. The network finds the ball in all 14 stills that
show it; searching the whole frame, it reports one ball twice in two of them. The rendered frames have
no motion blur, noise or exposure changes.

## Using it on a real court

1. Mount the camera on the robot, or on anything that puts it 0.62 m above the floor.
2. Measure lens distortion with a chessboard. Park about 6 m from the hoop, facing it, write
   down 6 or more court points and their pixels (format in `app.py`), then
   `python -m rebounder.app calibrate landmarks.yaml -o front.yaml`.
   Errors should be a few px, and the camera position should match a tape measure.
3. Record with a short exposure (1/500 s or less; a blurred ball measures too big).
   `python -m rebounder.app track front.yaml --robot 3.2 3.0 -118 --video shot.mp4 --show out.mp4`
   For a recording made while driving, add `--odometry run.csv` (format in `app.py`).
4. Look at the annotated video. If the ball is missed often, lower `detector.min_score` first.
5. Time a rolling ball and set `dynamics.roll_decel_mps2`. Film a 1.8 m drop and set
   `dynamics.restitution` = sqrt(bounce height / 1.8).

## Not done

- Reading the wheel encoders and the gyro. `Odometry` turns their numbers into a pose, and nothing
  reads the hardware yet
- Correcting the drift. `Odometry.reset()` is meant for the AprilTag at the dock; nothing calls it
- Motor driver
- Telling the planner where the player is (`plan(..., player=)`)
- Obstacles: hoop post, walls, benches, people
- Speed on the Pi 5, unmeasured. On a 4-core cloud machine one frame takes about 24 ms with the
  network and 16 ms by colour; the Pi will be several times slower
