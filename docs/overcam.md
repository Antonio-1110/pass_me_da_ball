# Overhead camera

`overcam/` films a basketball game with a camera that hangs on four cables over the court, like a Skycam. It works
out from the pictures where play is, and says how fast each of the four winches has to turn and how fast the camera
has to pan and tilt. It uses the ball network from `rebounder/` and the ball tracking from `streamcam/`.

**Status: simulation only.** No winch, cable, gimbal or real picture has been part of any test.

## What it does

The camera has fixed stations: several for each half, which take turns, and one at half court. It hangs still at one of them, or it
flies to another in a straight line. It never follows the ball.

```text
 ┌───────────────┐   play leaves   ┌────────────┐   play leaves   ┌────────────────┐
 │ left 1, 2, 3  │ ──────────────► │ half court │ ◄────────────── │ right 1, 2, 3  │
 │               │ ◄────────────── │            │ ──────────────► │                │
 └───────────────┘   and goes on   └────────────┘   and goes on   └────────────────┘
  hangs still, sees                stays here while                hangs still, sees
  its half                         play is held up                 its half
```

| State | What the camera does | What ends it |
|---|---|---|
| `right 1`, `left 2`, ... | Hangs still and shows that half | Play is on its way out or is held up around half court, the half is empty for 0.5 s, or it is time for the next angle |
| `half court` | Shows the middle: 94% of the court up to 7 m either side of the line. It also starts here | Play has clearly gone to one half, with the ball |
| `to right 1`, `to half court`, ... | Flies to that station, 1.4 to 5.3 s between half court and a half | It arrives, or play goes elsewhere: then it bends off to the new station without stopping |
| `stopped` | Stays where it is | Pictures come again (none for 1 s), or `reset()` after a fault |

- **A change of ends** always goes over half court. When play runs through, the camera is told to fly on before it gets there, and passes without
  stopping. When the defence holds play up, it stays, and does not turn from half to half with every pass.
- **Held up** means: the middle of the players is within 4.5 m of half court and moves slower than 1.5 m/s along the court, for 0.8 s.
- **Clearly gone** means: the middle of the players is 4 m from half court and would be 7 m from it in 1.3 s, or it has been 4 m away for 2 s. If the ball
  is seen on the other side, the camera stays.
- **Nobody to be seen:** it looks at the other half, then at half court, then at each half once for 4 s, waits 30 s at half court and looks again.
- **The next angle:** each time play comes back to a half, the camera goes to the next station of that half: 1, 2, 3, 1. When play stays in
  one half it also changes after 15 s (`director.rotate_s`, 0 turns this off), but not while play moves along the court faster than 1.5 m/s.
- **On its way out** means: the middle of the players moves to the other half at more than 0.8 m/s and would be there in 1.3 s, or the ball is
  already 1 m past half court and going on. Not when all players stay deep in this half: then something else was taken for the ball.
- **A wrong change is taken back** once all players have been in the other half for 0.5 s and stay there.

### Stations

| For the right half | Camera (x, y, z) | Looks at | |
|---|---|---|---|
| `right 1` | 10, 2, 6.8 | 18.5, 7.5, 1 | Over the near side, behind the attack |
| `right 2` | 14.5, -2, 6.8 | 20, 6, 1 | Beside the court |
| `right 3` | 9.5, 4.5, 6.8 | 19, 7.5, 1 | Behind the attack, further towards the middle |
| `half court` | 14, -2, 7.1 | 14, 5, 1 | Beside the court, looks straight across |

Metres. x runs along the court from the left end line, y across it from the near sideline, z is the height. The left half has the mirror
images. All of them are near one sideline, because play that changes ends then passes in front of the camera. From stations over the middle
or on both sides it has to swing right round, and had the ball in the picture 80 to 88% of the time.

### Choosing your own

`tools/overhead_planner.html` is a page that shows the hall, the cables and all stations in 3D. Open it in a browser (it loads three.js from the
internet). Drag a camera, the arrow above it for its height, or the point it looks at. It shows what the camera sees, how much of its half
that is, the pull in the cables and how long the flights take, and plays the flights. `Copy settings` gives a file for the controller:

```yaml
director:
  rotate_s: 15
  right:
  - [10.0, 2.0, 6.8, 18.5, 7.5, 1.0]
  - [14.5, -2.0, 6.8, 20.0, 6.0, 1.0]
  half_court: [14.0, -2.0, 7.1, 14.0, 5.0, 1.0]
```

Without `left` the left half mirrors the right one. `python -m overcam.sim --config overhead.yaml` scores it in made-up games. The page
repeats a few sums of this folder in JavaScript; `tests/test_planner.py` compares the two.

## How it works

```text
picture ─► ball network ───► which find is the game ball ─┐
      └──► people network ─► where they stand on court ───┴─► director: which station
                                                                 │
   winch encoders, cable pull ─► where the camera is ─┐          ▼
                                                      ├─► straight flight ─► 4 cable speeds
                                          gimbal ─────┴──────────────────────────► pan and tilt speed
```

- `director.py` is the state machine. Players are placed on the court by their feet, so spectators don't count. A ball that lies next to
  the court, or that is 9 m from the middle of the players, is not the game ball.
- `stations.py` holds the stations, checks that they are in the box and that the gimbal can look that way, and refuses the others by name.
- `rig.py` turns a movement into cable speeds, and cable lengths into a place. Four cables pull on a camera that three could hold.
  The spare pull is used to keep all of them tight, between 15 and 400 N.
- `camera.py` puts it together. Pictures may be slow (10 a second); the motors get new speeds 50 times a second.
- When it starts, or after `reset()`, the camera may hang anywhere: it goes straight to a station from there.

```python
cam = OverheadCamera(load_config("my.yaml"))
cam.see(t, picture)                                              # in one thread, for every picture
cmd = cam.control(t, Sensors(paid_out, tension, pan, tilt))      # in another, 50 times a second
cmd.line_speeds, cmd.pan_dps, cmd.tilt_dps                       # m/s for each winch (+ lets out), deg/s
cmd.state                                                        # "left 1", "to right 2", ...
```

## Safety

It stops all winches, until `reset()`, when a cable is slack or pulls too hard, a sensor gives no number, or the camera is more than
0.6 m from where it should be. It stops flying when no picture has come for 1 s. It never plans a flight outside
its box (`rig.low`, `rig.high`), and refuses a config where the cables could not hold the camera somewhere in the box.

That is not enough to hang 5 kg over people. A real one also needs brakes that close without power, a second
line that catches the camera, a stop button, winches that stop by themselves when no speed has come for 0.1 s, and somebody
qualified to check the anchors. Test it over an empty court.

## Results

`python -m overcam.sim --first 2000`: 40 games of 2 minutes that nothing was tuned on, with the made-up games of
`streamcam/sim.py`. The cables are springs, the winches lag, and encoders, load cells and gimbal have small errors.

| | Stays at half court | One angle per half | Three angles |
|---|---|---|---|
| Ball in the picture | 52% | 93% | 92% |
| Longest time without the ball, mean per game | 8.3 s | 3.0 s | 3.1 s |
| Players in the picture | 58% | 93% | 92% |
| Camera neither flies nor turns | 98% | 62% | 58% |
| Moves per minute | 0.2 | 3.2 | 4.1 |
| Degrees turned per minute | 24 | 427 | 437 |
| Metres flown per minute | 0 | 35 | 33 |
| Width of the ball in the picture, pixels | 18 | 17 | 18 |
| Furthest from the planned path, all games | 7 cm | 10 cm | 12 cm |
| Lowest pull in a cable, all games | 44 N | 43 N | 36 N |
| Highest pull in a cable, all games | 278 N | 279 N | 279 N |

**Play held up at half court.** With `--press` the defence often stops the offence there for 6 to 14 s: dribbling, passes over the line, a steal
now and then. In the version before this one a change of ends went straight from one half to the other, and faster. The same 40 games, three angles:

| | Before | Now |
|---|---|---|
| Held up at half court: ball in the picture | 59% | 89% |
| ... camera neither flies nor turns | 22% | 47% |
| ... orders to go to another part of the court, each time | 1.7 | 1.0 |
| ... degrees turned, each time | 205 | 77 |
| These games as a whole: ball in the picture | 82% | 94% |
| Games without it: ball in the picture | 93% | 92% |
| Games without it: camera neither flies nor turns | 64% | 58% |
| Fastest turn | 75 deg/s | 50 deg/s |
| How sharply turns start and stop (95% of the time below) | 170 deg/s2 | 69 deg/s2 |

The price is a longer flight at normal changes of ends, so the camera hangs still a little less there.

`rotate_s` also costs stillness. With the version before this one, 40 games of 1 minute: still 71% with 0 (only when play comes back) or 30 s, 65% with
15 s (the default), 54% with 8 s. The ball was in the picture 92 to 93% with each.

Changes to one angle per half, 40 games of 1 minute each, measured with an earlier version that flew straight between the halves:

| Change | Ball in the picture | Still | Note |
|---|---|---|---|
| none | 94% | 69% | |
| 70 degree lens instead of 84 | 87% | 69% | a half no longer fits |
| Turn at half the speed | 90% | 67% | |
| Fly at half the speed | 93% | 58% | turning matters more than flying |
| 5 pictures a second, results 0.22 s late | 93% | 69% | |
| Ball found 40% less often | 94% | 70% | |
| Winches turn 5% less than told | 94% | 69% | |
| Encoder zeros 2 cm off instead of 4 mm | 95% | 70% | up to 32 cm from the planned place, cables up to 220 N |
| Cables three times as stretchy | 94% | 69% | |
| Gimbal angle 1 degree off instead of 0.15, slowly changing | 94% | 13% | the picture wanders all the time |
| 40 spectators | 94% | 69% | |

Rendered pictures, with the real ball and people networks and three angles: five games of 26 s had the ball in the picture 92 to
100% of the time (mean 96%) and the camera still 58%, measured with the version before this one. The ball network found the ball in only 12 to 69% of the pictures where it
could be seen: from above it is small and has the colour of a wooden floor behind it. The players carry it through most of that.

## Known gaps

- The hardware: winches, cables, pulleys, gimbal, lens. All values marked ASSUMED in `overcam/config.py` follow from a choice.
- The pulleys are assumed 8.5 m up, two of them 4.3 m outside the sideline. Measure the gym first; `rig.anchors` and the
  stations go together, and the config is checked at the start.
- Finding the encoder zeros is not part of this. 2 cm is about as bad as it may be.
- The ball network was not trained on pictures from above. That is the first thing to improve.
- When play changes ends the picture swings over at up to 45 deg/s (`director.turn_speed`).
- Fast breaks: it loses the ball for up to 3 s in a typical game.
- Close-ups. The lens doesn't zoom, and the ball is about 18 pixels wide.
