# Rebound tracking and interception

`rebounder/` finds a loose ball with the robot's own front camera, predicts its flight, bounces and roll, and
works out where the rebound robot should meet it. It is separate from
`passer/` (it reuses its ball physics and camera classes) because it will run
for a different machine.

**Status: tested in simulation and on rendered pictures only.** It has never seen a
real camera image, and the robot does not exist yet. There is no motor driver:
the app prints and sends the plan, nothing more.

```text
 camera frame ─► detector ─► tracker (3-D position, velocity) ─► predicted path ─► planner ─► wheel command
                 orange,     cubature Kalman filter,             flight, bounces,   wait / chase /
                 round       court frame, using the              rolling            pursue
                             robot's pose per frame
```

| File | What it does |
|---|---|
| `config.py` | Every tunable. Values marked ASSUMED need measuring |
| `geometry.py` | The camera on its mast: place on the robot, projection, calibration |
| `detector.py` | Ball in a frame: colour and shape, plus motion while the robot is parked |
| `dynamics.py` | Ball motion: drag, floor bounce, rolling |
| `tracker.py` | 3-D state from pixels. Relearns the velocity when the ball hits something |
| `intercept.py` | Earliest reachable meeting point, and the wheel commands to get there |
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

It will not collect a ball within 1.5 m of the player if it is told where the
player is (`player=`). `app.py` does not pass that yet.

## What the robot's camera sees

The design's Camera Module 3 Wide, level, 0.62 m up. Parked at (3.2, 3.0) facing the
hoop it does **not** see the shot: the ball comes into view on its way down, a little
below the rim. Tilting the camera 10 degrees up or down, or waiting nearer the middle, made no clear
difference in simulation (80 shots each). Tilting it 20 degrees up was much worse, because
the floor in front of the robot drops out of view.

While parked, the detector also asks that the ball moves. While driving, everything in the
picture moves, so it relies on colour, shape and the tracker's idea of where to look.

## Simulation results

The same 100 shots from 4 to 7.2 m in every row, robot camera only, robot at 2 m/s and 1.5 m/s²:

| Robot strategy | Collected | Rolled out of the area | Median time from rebound |
|---|---|---|---|
| wait until the ball is under 1 m/s | 37 | 58 | 7.9 s |
| predict | 42 | 52 | 5.8 s |
| predict, robot at 3 m/s and 2 m/s² | 52 | 43 | 5.9 s |
| wait, barrier around the area | 70 | 0 | 9.8 s |
| predict, barrier around the area | 75 | 0 | 6.9 s |

The rest reached the player, came to rest where the robot may not go (against the barrier or
next to the player), or were never seen. Differences of a few shots are noise.

- Most losses are balls that roll away faster than the robot drives.
- The simulated ball is not the one the tracker assumes: it spins, and its bounce, drag,
  grip and rolling friction are random for each shot. The camera is off by about 0.3° and
  2 cm, shakes while driving, and misses 8% of frames. The robot's own position is off by
  about 2 cm and 0.7°, but does not drift.
- How far real rebounds roll has not been checked, and the share that leaves the area
  depends directly on it.

Reproduce: `python -m rebounder.evaluate` (add `--barrier`, `--config`).

## Test on rendered pictures

16 stills and one complete missed shot were rendered in Blender from the robot's camera, in the
project's gym scene with a wooden floor.

- **Stills**, treated as if the robot were driving: ball found in 13 of the 14 checked where it
  is in view.
- **Full shot, closed loop** (192 frames at 30 fps): each frame was rendered from wherever the
  robot had driven to, searched by the real detector, and the robot steered on the result. It
  collected the ball 5.4 s after it hit the hoop. The ball was found in 14 of 18 frames while
  parked and 105 of 111 while driving, and the tracked position was 8 cm off in the floor plan
  (median, including a 60 ms delay). The simulation had estimated 5.1 s for this shot.
- About 8 other orange blobs per frame were found while driving, mostly in the warm glow on the
  walls. The tracker ignored them. This is the weakest point to check on a real court.
- In the last half second the ball is too close and too low to see, and the robot steers from
  memory.

One shot shows that the parts work together, not how often. The colour range was tuned on the
stills, which come from the same scene. The rendered frames have no motion blur, noise or
exposure changes, and the hoop is the only one in the gym.

## Using it on a real court

1. Mount the camera on the robot, or on anything that puts it 0.62 m above the floor.
2. Measure lens distortion with a chessboard. Park about 6 m from the hoop, facing it, write
   down 6 or more court points and their pixels (format in `app.py`), then
   `python -m rebounder.app calibrate landmarks.yaml -o front.yaml`.
   Errors should be a few px, and the camera position should match a tape measure.
3. Record with a short exposure (1/500 s or less; a blurred ball measures too big).
   `python -m rebounder.app track front.yaml --robot 3.2 3.0 -118 --video shot.mp4 --show out.mp4`
4. Tune `detector.hsv_low/high` for your ball and lights. The defaults were set on rendered
   pictures, where the floor is a yellower, paler orange than the ball.
5. Time a rolling ball and set `dynamics.roll_decel_mps2`. Film a 1.8 m drop and set
   `dynamics.restitution` = sqrt(bounce height / 1.8).

## Not done

- Odometry: the tracker needs the robot's pose for every frame. `RebounderPipeline.step()`
  takes it, but nothing provides it yet, so the command line only works with the robot parked
- Motor driver
- Telling the planner where the player is (`plan(..., player=)`)
- Speed on the Pi 5, unmeasured
