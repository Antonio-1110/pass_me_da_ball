# Rebound tracking and interception

`rebounder/` finds a loose ball with the robot's own front camera, predicts its flight, bounces and roll, and
works out where the rebound robot should meet it. If that fails, it keeps going after the
ball until it has it, and then takes it to the thrower. It is separate from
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
                 wheel encoders, gyro ─► odometry ◄─ court lines in the frame
```

| File | What it does |
|---|---|
| `config.py` | Every tunable. Values marked ASSUMED need measuring |
| `geometry.py` | The camera on its mast: place on the robot, projection, calibration |
| `detector.py` | Ball in a frame: a trained network, or by colour and shape |
| `ball_nano.onnx` | The network's weights (3.6 MB) |
| `coco_nano.onnx` | The same network as published, for people and things in the way |
| `nav.py` | Routes round obstacles, inside the boundary; braking for what is ahead |
| `area.py`, `area.html` | The map page for drawing the boundary |
| `odometry.py` | Robot pose at the moment a frame was captured |
| `locate.py` | Corrects that pose with the court lines and the thrower's tags the camera sees |
| `dynamics.py` | Ball motion: drag, floor bounce, rolling |
| `tracker.py` | 3-D state from pixels. Relearns the velocity when the ball hits something |
| `intercept.py` | Earliest reachable meeting point, wheel commands to get there |
| `search.py` | Where to look when the ball is out of sight |
| `fetch.py` | Puts those together for one ball. The simulator and the app both run this |
| `deliver.py` | The whole round: fetch, take the ball to the thrower, let it go, wait for the next shot |
| `wide.py` | A fisheye camera for people beside the robot |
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
keeps a map of where the ball could be (`search.py`): mostly along the predicted path, a few
places anywhere nearby. Each picture without a ball crosses off what it showed, but not what is
behind a person, too far away, or on the floor right in front of the robot, where the camera
can't see. It then turns, steps back or drives, whichever shows the most of what is left for the
time it takes. If it never saw the ball at all, it starts looking 4 s after the shot, from the hoop
outwards into the court.

It will not collect a ball within 0.6 m of the player if it is told where the
player is (`player=`). `app.py` does not pass that yet.

## Setting the boundary

`python -m rebounder.area` prints an address. Open it on a phone on the same network, drag the
corners to where the robot may go, put posts and benches where they stand, and press Save. That
writes `area.yaml`; start the tracker with `--area area.yaml`. A robot that is running keeps its
old boundary until it is restarted. **Without a boundary it may go 35 m from the hoop.**

<img src="images/boundary-map.png" width="300" alt="The boundary page on a phone">

- The robot's nose sticks out 0.15 m over the line, and up to 0.4 m during the last metre to a ball.
  Its position is also a little off, more so where it sees no court lines. Keep the line half a metre or more away from steps and roads.
- If the ball leaves the boundary, the robot stops at the line and watches it.
- The boundary is in court coordinates, so it is only as right as the robot's starting position.

## Obstacles

Fixed things come from the map. People, dogs, chairs, bags and bicycles come from the camera, every fifth
frame, and are placed by where they touch the floor. The robot plans the shortest way round all of
them, leaves about 0.4 m extra round people, and brakes for anything straight ahead. Near a person in
front or to the side it only goes as fast as it can stop if they step towards it, and it keeps to 0.5 m/s in a
direction until that has been searched for people a few times. A person out of view is remembered for 5 s, and taken to
walk on for the first 3 s, or to have stopped anywhere on the way.

**Most people it still drives into come in from the side, just outside the camera's 102° view.** Before, it took people to stand still
1 s after they left the picture. In two tests on fresh runs (contact: the robot closing in at more than 0.3 m/s):

| | Before | Now | Now, with a camera to each side |
|---|---|---|---|
| 4 hours of driving to random places, people often heading for the robot: contacts | 33 | 15 | 1 |
| ... mean speed | 0.93 m/s | 0.84 m/s | 0.90 m/s |
| 720 shots with people in the way: shots with a contact | 12 | 7 | not run |

- In the shots it costs about 0.7 s per ball; in 480 of them it fetched 452 of 466 balls within 60 s, before 456 of 467.
- The side cameras are simulated only: the same type of camera at the same height, turned 80° left and right. The planner takes
  people from any camera (`Navigator.see`). For the one wide camera `app.py` can read, see below.
- Not repeated on rendered pictures.

**How wide the view has to be.** Without the ball, 5.3 hours of driving among people who often head for the robot:

| | Contacts | Mean speed |
|---|---|---|
| 102° view, as now | 31 | 0.86 m/s |
| ... top speed 0.8 m/s instead of 2 | 37 | 0.52 m/s |
| ... brakes twice as hard | 28 | 0.99 m/s |
| ... looks for people 10 times a second instead of 5 | 26 | 0.85 m/s |
| ... creeps while somebody could be just out of view | 14 | 0.52 m/s |
| 122° | 11 | 0.83 m/s |
| 162° | 4 | 0.84 m/s |
| 182° | 0 | 0.90 m/s |

In 400 whole rounds with the ball and two people walking about, the robot drove into somebody in 7. Creeping didn't
help there (also 7) and took 8 s longer per round, so it is not in the code. With a 182° view it was 4, all while reversing.
It now reverses at 0.3 instead of 0.5 m/s, and not at all when somebody was last seen close behind. With both, 0 of 400
at over 0.3 m/s and 4 slower touches while reversing, in the same time per round. With today's 102° and the new reversing it was 9,
no real difference to 7. So what is left needs a wider view, not other software. These wide views were simulated as two
more cameras for people only, turned 10, 30 or 40° to each side.
The simulated people never look where they walk and never step aside.

**A fisheye for people** (`wide.py`, off unless `wide.use: true`). A second camera above the front one, for people only; the ball
stays with the front camera. Its picture is unrolled onto a cylinder 190° wide, the network runs once on that, and the boxes go to
the planner like the front camera's. The two cameras take turns, so no frame has two people searches. The defaults are for a 5 MP
OV5647 module with a [220° lens](https://www.arducam.com/product/arducam-ultra-wide-angle-fisheye-5mp-ov5647-camera-for-raspberry-pi/)
at 1296x972. The focal length is worked out from the lens's stated angle, not measured.

What the stock network found in 300 rendered fisheye pictures from 25 scenes, people not hidden behind others:

| Distance | Found |
|---|---|
| 0.6-1 m | 85 of 106 |
| 1-2 m | 197 of 212 |
| 2-4 m | 189 of 201 |
| 4-9 m | 169 of 205 |

Within 4 m that is 91%, the same beyond 45° to the side as in front. The position is typically 0.2 m off, and there were 26 false
boxes in the 300 pictures. One picture takes 34 ms on the cloud machine.

The same 400 rounds, simulated with about these miss rates and false boxes: 395 balls returned, no contact at over 0.3 m/s and 4 slower
touches while reversing. The front camera alone drove into somebody in 9.

- `app.py` reads the fisheye from a recording (`--wide-video`), not live yet.
- Lens and pictures are simulated. A real one needs calibrating (`cv2.fisheye.calibrate`; its numbers go in `wide` in the config).

**This is not a safety system.** The camera sees no floor nearer than 0.9 m, nothing to the side
or behind, and the network misses people. Benches and posts that are not on the map are not seen at
all. The real robot also needs a bumper switch that cuts the motors, and an emergency stop.

The published network was checked on 63 COCO basketball photos: it found 94% of people taller than 300 px,
83% at 150-300 px and 77% at 75-150 px. Most of those photos were in its training data, so expect less.
In the rendered shot below it found the shooter dummy and placed it 0.2 m from its true position, 3 m away.

## What the robot's camera sees

The design's Camera Module 3 Wide, level, 0.62 m up. Parked at (3.2, 3.0) facing the
hoop it does **not** see the shot: the ball comes into view on its way down, a little
below the rim. Tilting the camera 10 degrees up or down, or waiting nearer the middle, made no clear
difference in simulation (80 shots each). Tilting it 20 degrees up was much worse, because
the floor in front of the robot drops out of view.

## Simulation results

**This table and the next were made before the ball filter and the slowing near people were added.** On 200
newer shots in the hall without people, the version with those two fetched 195 in 7.7 s (median). On the 200 shots
below, on open ground, the current version fetches 195 in 8.8 s and the other 5 end at the player.

The same 200 shots from 4 to 7.2 m in every row, robot camera only, robot at 2 m/s and 1.5 m/s²:

| Floor | Robot strategy | Fetched | Median time from rebound | 90% within |
|---|---|---|---|---|
| open ground, no edges | wait until the ball is under 1 m/s | 197 | 14.5 s | 23.8 s |
| open ground, no edges | predict | 199 | 8.9 s | 14.0 s |
| open ground, no edges | predict, robot at 3 m/s and 2 m/s² | 198 | 6.2 s | 10.2 s |
| hall, walls 2 m outside the court | wait | 196 | 11.8 s | 18.2 s |
| hall, walls 2 m outside the court | predict | 199 | 7.3 s | 12.0 s |

Nearly all the rest ended at the player's feet or next to them, where the robot leaves them alone.
These shots were not used while developing. Differences of a few shots are noise.

The same hall and shots with the hoop's stand, two benches, the shooter and two people who walk about
without looking:

| | Fetched | Median time | Shots in which it drove into a person | ... into a bench or the stand |
|---|---|---|---|---|
| avoidance off | 199 | 7.2 s | 35 | 3 |
| avoidance on | 196 | 7.7 s | 6 | 1 |

Slowing down near people came later. 800 other shots, current version, with that rule on and off:

| | Fetched | Median time | Shots in which it drove into a person | Contacts faster than 1 m/s |
|---|---|---|---|---|
| rule off | 754 | about 7.9 s | 20 | 8 |
| rule on (default) | 758 | about 9.2 s | 11 | 2 |

Hits are rare, so the size of the gain is uncertain: on 200 other shots the version before had 1 and this one 3.
To trade it back for speed, set `nav.step_mps` lower and `nav.unseen_mps` higher.

- "Drove into" means contact while the robot was closing in at more than 0.3 m/s. People also walk into the robot;
  that is not counted.
- In most of the hits that are left somebody walks in from the side, where the camera sees them late or not at all.
- With avoidance off the simulated robot drives through benches as if they were air, so its times and
  its 199 are flattered.
- The 2 balls it did not get lay between a bench and the wall, where it does not fit.
- The simulated ball is not the one the tracker assumes: it spins, and its bounce, drag,
  grip and rolling friction are random for each shot. The camera is off by about 0.3° and
  2 cm, shakes while driving, and misses 8% of frames.
- The robot does not know its true position. It starts about 2 cm and 0.7° off, its wheels are
  about 1% off in size, and its gyro is about 0.5% off in scale and creeps about 0.1° per second.
  Wheel slip is not simulated.
- How far real rebounds roll has not been checked, and the time to fetch depends on it.

Reproduce: `python -m rebounder.evaluate` `--shots 200 --first-seed 2000` (add `--walls`, `--clutter`, `--config`).

## Finding the ball in real photos

There is no footage from the project's own camera yet, so the detector was tested on public photos:
basketball pictures from Open Images. Training used 374 photos and the rendered pictures described below. The test used 553 others, by
photographers who are not in the training set. Each photo was scaled so the ball has the size below,
and a 416 px window around it was searched. Partly hidden and cut-off balls were not counted.

| Ball in the picture (width) | Balls tested | Found by colour | Found by the network | False finds per window, colour | network |
|---|---|---|---|---|---|
| 12 px (12 m away) | 230 | 22% | 80% | 0.8 | 0.08 |
| 20 px (7 m) | 227 | 47% | 89% | 2.0 | 0.07 |
| 30 px (5 m) | 220 | 42% | 92% | 3.5 | 0.03 |
| 50 px (3 m) | 194 | 36% | 95% | 4.4 | 0.04 |
| 100 px (1.5 m) | 109 | 39% | 98% | 3.3 | 0.01 |

Colour fails because real balls are brown, dark red or striped as often as orange, and so are floors,
hands and shirts. The colour detector is still there (`detector.model: ""`) as the fast option.
These photos are mostly sharp and taken by people standing up; the robot looks up from 0.62 m.

The network is YOLOX-Nano (Apache-2.0), pretrained on COCO, retrained for 10,000 steps of 64 crops: photos, rendered
pictures, and basketballs cut from the training photos and pasted into COCO photos of other sports. Then 4,500 steps of 48 larger crops,
a quarter of them rendered pictures from the overhead camera (`overcam/`).

Searching for a lost ball halves the frame, so a ball 7 m away is about 10 px wide there. Same test, against the network used before:

| Ball in the searched picture | Found, before | Found, now | False finds, before | now |
|---|---|---|---|---|
| 6 px (12 m away) | 4% | 36% | 0.23 | 0.20 |
| 8 px | 33% | 62% | 0.18 | 0.13 |
| 10 px (7 m) | 67% | 71% | 0.21 | 0.10 |

From 12 px up it finds up to 2 points fewer than before.

On 153 rendered pictures from the overhead camera, from games and floors that training did not have (337 balls at least half visible),
against the same network without the overhead pictures in its training:

| Search | Found, without | Found, now | False finds per picture, without | now |
|---|---|---|---|---|
| Whole picture at half size, as `BallNet` does | 50% | 85% | 0.30 | 0.27 |
| Whole picture at full size | 85% | 93% | 0.33 | 0.29 |
| Window round the expected place | 87% | 94% | 0.04 | 0.02 |

Those are the same kind of rendering as in training. The whole drives below were run with the network before this one.
Photos: Open Images, CC BY 2.0, annotations CC BY 4.0, by Google. None are in this repository.

## Test on rendered pictures

15 stills and one complete missed shot (192 frames) were rendered in Blender from the robot's camera, in the
project's gym scene. The network was not trained on any of them. The numbers are for the network before it was
also trained on rendered pictures.

| | Colour | Network |
|---|---|---|
| Shot: found, of 129 frames with the ball in view | 120 | 129 |
| Shot: false finds per frame | 4.6 | 0.01 |
| Shot: floor-plan position error, median / 90% | 10 / 23 cm | 5 / 9 cm |

This replays frames rendered along the path the robot took when it steered by colour; it collected that
ball 5.4 s after the rebound. The closed loop was not rendered again with the network. The network finds the ball in all 14 stills that
show it; searching the whole frame, it reports one ball twice in two of them. The rendered frames have
no motion blur, noise or exposure changes.

## Whole drives on rendered pictures

Here every camera frame is drawn while the robot drives (three.js, 15 frames/s, with motion blur, noise and JPEG
artefacts), and both networks look at it, so a wrong detection sends the robot the wrong way. Scenes differ in hall or
outdoors, floor, light, ball colour, cones, and three animated people. Limit: 30 s.

The ball network was also trained on 1,650 such pictures, with other surroundings, floors and walls than the test
scenes (the same four people models, hoop and ball patterns, though). 24 scenes that were not used while developing:

| | Fetched within 30 s | Median time | Ball found when in view | False balls per frame | Shots with a person hit |
|---|---|---|---|---|---|
| before | 20 | 12.8 s | 74% | 0.18 | 0 |
| now | 20 | 9.1 s | 87% | 0.13 | 1 |

- Before, heads, lamps, windows and knots in wood were taken for balls, and the robot forgot where the real one was.
  Now a round thing that hangs in the air without falling is not a ball, and nothing takes over from a ball on the floor.
- Of the 4 it still missed, in 2 the ball lay against a fence or under a bench and the robot stopped short of it (it gets
  both now, see the next section). In the other 2, people were in the way.
- These pictures are cleaner than a real court. They show what breaks, not how well it will work.

## Finding a ball it lost sight of

The old search drove along the predicted path, turned all the way round, and widened out. The new one is described
under ["Intercept" means meeting it low](#intercept-means-meeting-it-low). Both on the same shots, none of them used to tune the new one:

| | Old search | New search |
|---|---|---|
| Rendered drives, 24 new scenes: fetched within 30 s | 19 | 22 |
| Simulator, 231 balls, people block the view and three things on the floor look like a ball now and then: within 30 s | 216 | 221 |
| ... within 60 s | 224 | 226 |
| ... mean time (60 s if never) | 14.0 s | 13.2 s |
| ... 90% within | 24.6 s | 21.6 s |
| Shots in which it drove into a person, 720 such shots | 14 | 17 |

- In the other 2 rendered scenes the ball ended at the player, so the new search got every ball it could. The 3 scenes missed in
  the section below are fetched now too, in 12 to 21 s. In the 19 scenes both fetched it is about 1 s slower on average, mostly
  because of one (29 s instead of 7 s).
- The rendered scenes had been driven once with an earlier version of the new search (also 22), before two later fixes.
- 14 against 17 is too close to call. In nearly all of these somebody came in from the edge of the picture; none happened while
  stepping back.
- In 120 other such shots a robot that is told where the ball is fetched 112. In the other 6 the ball lay where it doesn't fit,
  such as between a bench and the wall. The new search also got 112, but took 15 s on average instead of 12 s.

## Knowing where it is

Wheels and gyro drift. In every third frame the court lines on the map (`court` in `config.py`, a FIBA
court by default) are looked for close to where they should be, and the pose and the camera's tilt that fit best are
used. Tested on rendered pictures with a camera up to about 0.6° and 2 cm off:

| | Wheels and gyro only | With court lines |
|---|---|---|
| 120 stills, starting about 22 cm off: error, median / 90% | 22 / 42 cm | 3 / 14 cm |
| the same stills with a volleyball court painted over it | 22 / 42 cm | 3 / 13 cm |
| 5 minutes of driving without a break, 3 scenes: median error | 0.6, 1.6 and 1.9 m | 1, 3 and 5 cm |
| ... largest error | 1.3, 3.4 and 9.8 m | 0.3, 0.5 and 0.8 m |

- Whole fetches in 24 further scenes: 21 of 24 with the lines, 22 without, so no difference. One fetch is too short
  for the drift to matter much (largest error 0.3 m against 0.7 m). It matters over a session.
  In the 3 it missed, it lost sight of the ball and did not find it again in time, once with the ball right beside it.
- Three earlier scenes with a ball against a wall or under a bench, one slow (27 s) and two missed: now 7, 14 and 13 s.
  They were chosen because they went wrong, so this is no measure of how often it helps.
- In the wooden halls lines were found in only 40 to 50% of the frames. With none in view the pose drifts as before.
- Your lines have to be on the map. If the court is not FIBA size, measure it and change `court.lines` and `court.arcs`;
  empty lists switch this off. Lines cannot give the position from nothing, only correct one that is roughly right.
  The tags on the thrower can, see the next section.
- It takes about 17 ms per use on the cloud machine.

## Bringing the ball back

With the thrower's place in the config, the robot takes each ball there and goes back to waiting:

```yaml
dock:
  at: [2.6, 3.6, 180]     # middle of the thrower's floor opening, and the direction a ball rolls in
```

The robot comes in on the opening's axis at up to 0.8 m/s, spins the roller backwards about 1.1 m before the opening
and brakes. The ball rolls the rest by itself, so the robot never stops to hand it over. If the ball stays next to
the thrower and the robot sees it, it fetches it again. If somebody stands in front, it waits, then goes round if there is room.

**Finding the way back needs no SLAM.** The thrower stays where it is, so two printed AprilTags on it (36h11, numbers
0 and 1, 16 cm, one either side of the opening; each fits on A4) say where the robot is every time it comes back. That
undoes the drift of one trip, also on a court without lines. They also give the position from nothing: start
`app.py track` without `--robot`, and the robot turns until it sees them. Court lines, where there are any,
help in between. SLAM would only add something where there are no lines and the tags are out of sight for minutes.

One tag is not enough: from 3 m a small flat tag fits two mirrored positions, and in one round the robot moved itself 2.9 m
that way. With two tags 60 cm apart that did not happen again.

400 simulated rounds, two people walking about, no court lines, only the tags. The shooter doesn't stand on the 3 x 2 m in
front of the thrower, and kicks a ball that comes to their feet away, in a random direction at 1.5 to 3.5 m/s:

| | |
|---|---|
| Ball back in the thrower | 396 |
| Ball in the gap behind a bench, where the robot doesn't fit | 4 |
| Kicked away by the shooter, all of them brought back | 11 |
| Rounds in which the robot drove into a person / a bench or the stand | 13 / 7 |
| Median time: fetch / back / to its place | 10 / 11 / 1 s, 23 s in all |

With the benches right against the wall, 200 of 200 came back. All this is with a simulated camera and robot: the ball is
seen in 92% of the frames, the pickup always works, and nothing breaks down.

### Why not every ball comes back

No miss was a ball out of bounds, but the simulated court has walls on its boundary, so a ball can't leave it. On an open
court the robot leaves a ball that rolls past the boundary, on purpose. What was wrong before:

- **The robot stood in front of a ball it could reach**, beside a wall, a bench or the thrower, because its map is a few cm
  off and said there was no room. It now creeps up to a ball it sees at 0.25 m/s, whatever the map says about things standing
  there. It still slows for people and never crosses the boundary.
- **It misjudged where it was**, by 0.4 to 1.2 m, and took a ball near the edge for one outside. If it can't get a ball it
  sees, it now drives to the thrower, corrects its position with the tags and tries again. With the position shifted by 1.2 m
  on purpose, 124 of 129 balls came back. The detour takes 15 to 30 s.
- **It kept 1.5 m away from balls near the player.** That is now 0.6 m. It drove into a person in 9 of 200 rounds against 8
  before, too few to tell apart.

These three took it from 176 to 182 of 200 rounds. In that test the shooter could stand right in front of the thrower (10 rounds
lost: the robot waits, and still does) and kept a ball that came to them (5 rounds). One more ball
dropped into the thrower through its top, a mistake in the simulator that is fixed.

What the setup has to provide: benches right against the wall, and the thrower where nobody stands in front of it.

- With nobody around, the way back takes 8 s on average (10 s before it learned to slow down for the turn into the axis).
- A robot that does 3 m/s and 2.5 m/s² instead of 2 and 1.5 would need 14 s per round instead of 17, with nobody around.
  Four other places and directions for the thrower near the hoop changed it by 1.5 s at most.
- 216 rendered pictures with the tags: up to 2 m away they are found in all 36 where the robot isn't turning, and the
  position from that one picture is 2 to 3 cm off (median). At 2 to 4 m it is 14 cm off, further away they are often missed.
  While the robot turns at 2 rad/s, they are found in 22 of 36 pictures within 4 m, against 72 of 72 without turning.
- 12 whole rounds where every camera frame is a rendered picture, 6 of them with the thrower up to 10 cm and 4° off
  the place in the config: 9 came back, before the changes above. Of the other 3, one ball lay
  behind a bench and one round had the player standing in front of the thrower.
- With the thrower off its place like that in the simulator, the robot brushed it in 2 of 80 rounds. It now keeps
  8 cm more clear of it: 0 of 80, in the same time. The drop lands either way, because the tags move with the thrower.
- The robot does not learn whether the ball went in unless it sees it. The thrower should tell it.
- The opening, the roller's push and how the ball rolls into it are assumptions from the Dec 2026 design.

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
- A sensor in the robot's pocket (`holding`), and a signal from the thrower that the ball went in
- Motor driver
- Reading the fisheye live, see Obstacles
- Telling the planner where the player is (`plan(..., player=)`)
- A bumper switch and emergency stop, see Obstacles
- Benches that are not on the map
- Speed on the Pi 5, unmeasured. On a 4-core cloud machine one frame takes about 24 ms with the
  network and 16 ms by colour; the Pi will be several times slower
