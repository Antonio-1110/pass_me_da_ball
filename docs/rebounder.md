# Rebound tracking and interception

`rebounder/` finds a loose ball, predicts its flight, bounces and roll, and
works out where the rebound robot should meet it. It is separate from
`passer/` (it reuses its ball physics and camera classes) because it will run
for a different machine.

**Status: tested in simulation and on rendered video only.** It has never seen a
real camera image, and the robot does not exist yet. There is no motor driver:
the app prints and sends the plan, nothing more.

```text
 camera frame ─► detector ─► tracker (3-D position, velocity) ─► predicted path ─► planner ─► wheel command
                 orange,     cubature Kalman filter,             flight, bounces,   wait / chase /
                 round,      any number of cameras               rolling            pursue
                 moving
```

| File | What it does |
|---|---|
| `config.py` | Every tunable. Values marked ASSUMED need measuring |
| `geometry.py` | Calibrated camera: pose from known court points, projection |
| `detector.py` | Ball in a frame from a fixed camera (colour + motion + shape) |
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

## Simulation results

100 shots from 4 to 7.2 m, the same shots in every row, robot at 2 m/s and
1.5 m/s², starting at (3.2, 3.0):

| Cameras | Robot strategy | Collected | Rolled out of the area | Median time from rebound |
|---|---|---|---|---|
| robot | wait until the ball is under 1 m/s | 37 | 58 | 7.8 s |
| station + robot | wait until the ball is under 1 m/s | 38 | 58 | 7.9 s |
| robot | predict | 46 | 50 | 5.7 s |
| station | predict | 35 | 57 | 5.5 s |
| station + robot | predict | 48 | 48 | 5.6 s |
| station pair, 0.6 m apart + robot | predict | 50 | 46 | 5.8 s |
| both sides of the court + robot | predict | 49 | 46 | 6.0 s |
| station + robot, **robot at 3 m/s, 2 m/s²** | predict | 55 | 41 | 5.5 s |
| station + robot, **barrier around the area** | predict | 83 | 0 | 6.3 s |

The rest reached the player or were never found. Differences of a few shots are noise.

- What limits the robot is reaching the ball, not seeing it. Given the ball's exact
  future path, the planner found a catchable point in 37 of the first 80 shots; the
  closed loop collected 39 of those 80 (station + robot, an earlier noise setting).
- With the barrier, the misses looked at were balls resting against it, outside
  where the robot may drive.
- The simulated ball is not the one the tracker assumes: it spins, and its bounce,
  drag, grip and rolling friction are random for each shot. Cameras are off by about
  0.3° and 2 cm. How far real rebounds roll has not been checked against real shots,
  and the share that leaves the area depends directly on it.
- The simulation assumes the robot's camera reports the ball too. `detector.py`
  relies on a still background, so the moving camera still needs its own detector.

Reproduce: `python -m rebounder.evaluate` (add `--barrier`, `--setup`, `--config`).

## Using it on a real court

1. Fix a camera where it sees the hoop and the floor in front of it. Don't use the
   passer's camera: it turns to follow the player.
2. Measure lens distortion with a chessboard, write down 6 or more court points and
   their pixels (format in `app.py`), then
   `python -m rebounder.app calibrate landmarks.yaml -o station.yaml`.
   Errors should be a few px and the camera position should match a tape measure.
3. Record at 60 fps with a short exposure (1/500 s or less; a blurred ball measures too big).
   `python -m rebounder.app track station.yaml --video shot.mp4 --show out.mp4`
4. Tune `detector.hsv_low/high` for your ball. An orange-brown wooden floor is the likely
   trouble: the motion test should reject it, but that is untested.
5. Time a rolling ball and set `dynamics.roll_decel_mps2`. Film a 1.8 m drop and set
   `dynamics.restitution` = sqrt(bounce height / 1.8).

## Not done

- Ball detection from the moving robot camera
- Robot pose: `app.py` plans from the fixed waiting spot given by `--robot`
- Motor driver, robot-side receiver and clock sync between the two Pis
- Speed on the Pi 5: unmeasured. One 1536x864 frame takes about 8 ms on a cloud PC core
