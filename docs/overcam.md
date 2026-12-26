# Overhead camera

`overcam/` films a basketball game with a camera that hangs on four cables over the court, like a Skycam. It works
out from the pictures where play is, and says how fast each of the four winches has to turn and how fast the camera
has to pan and tilt. It uses the ball network from `rebounder/` and the ball tracking from `streamcam/`.

**Status: simulation only.** No winch, cable, gimbal or real picture has been part of any test.

## What it does

The camera has three fixed stations. It hangs still at one of them, or it flies to another along one straight line. It never
follows the ball.

```text
          play is in         play is in
         the left half      the right half
              ┌──── to left ◄────┐
              ▼                  │
          ┌──────┐           ┌───────┐
          │ left │           │ right │        hangs still, sees its whole half
          └──────┘           └───────┘
              │                  ▲
              └──── to right ────┘
     nobody left there, nor in the other half
              │                  │
              ▼                  ▼
              to half court ──► half court ──► looks at each half in turn, then waits
```

| State | What the camera does | What ends it |
|---|---|---|
| `right`, `left` | Hangs still and shows that half | Play is on its way to the other half, or the half is empty for 0.5 s |
| `to right`, `to left` | Flies to that station: 4.6 s from end to end (`side` 3.3 s), turning in the first 2.6 s | It arrives, or play turns back: then it goes back along the same line, but not within 4 s |
| `half court`, `to half court` | Shows the middle of the court. It starts here, and comes here when both halves were empty | It sees play. Otherwise it looks at each half once for 4 s, waits 30 s and looks again |
| `stopped` | Stays where it is | Pictures come again (none for 1 s), or `reset()` after a fault |

- **On its way** means: the middle of the players moves to the other half at more than 0.8 m/s and would be there in 1.3 s, or the ball is
  already 1 m past half court and going on. Not when all players stay deep in this half: then something else was taken for the ball.
- **A wrong change is taken back** once all players have been in the other half for 0.5 s and stay there.

### Stations

| | `above` (default) | `side` |
|---|---|---|
| For the right half | 4 m behind half court, 2 m inside the near sideline, 6.8 m up | 2 m past half court, 2 m outside the near sideline, 6.8 m up |
| Looks | At the basket, 57 degrees to the side | Across the court, 30 degrees to the side |

The left half is the mirror image, half court is in the middle between them. `director.style` picks the column, and
`director.above_eye`, `above_aim` and so on the places. `rail.py` works out how fast the line between them may be flown.

`above` hangs near the sideline and not over the middle of the court for one reason: play that changes ends passes in front of it. From
stations over the middle (y 7.5) it had to swing out to the side to turn, took 2 to 3 times as long, and had the ball in the picture 80% of the time.

## How it works

```text
picture ─► ball network ───► which find is the game ball ─┐
      └──► people network ─► where they stand on court ───┴─► director: which station
                                                                 │
   winch encoders, cable pull ─► where the camera is ─┐          ▼
                                                      ├─► flight along the rail ─► 4 cable speeds
                                          gimbal ─────┴──────────────────────────► pan and tilt speed
```

- `director.py` is the state machine. Players are placed on the court by their feet, so spectators don't count. A ball that lies next to
  the court, or that is 9 m from the middle of the players, is not the game ball.
- `rail.py` holds the stations and the line between them.
- `rig.py` turns a movement into cable speeds, and cable lengths into a place. Four cables pull on a camera that three could hold.
  The spare pull is used to keep all of them tight, between 15 and 400 N.
- `camera.py` puts it together. Pictures may be slow (10 a second); the motors get new speeds 50 times a second.
- When it starts, or after `reset()`, the camera may hang anywhere: it first goes straight to the nearest place on the line.

```python
cam = OverheadCamera(load_config("my.yaml"))
cam.see(t, picture)                                              # in one thread, for every picture
cmd = cam.control(t, Sensors(paid_out, tension, pan, tilt))      # in another, 50 times a second
cmd.line_speeds, cmd.pan_dps, cmd.tilt_dps                       # m/s for each winch (+ lets out), deg/s
cmd.state                                                        # "left", "to right", ...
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

| | Stays at half court | `above` | `side` |
|---|---|---|---|
| Ball in the picture | 51% | 94% | 96% |
| Longest time without the ball, mean per game | 8.6 s | 2.9 s | 1.8 s |
| Players in the picture | 57% | 94% | 96% |
| Camera neither flies nor turns | 98% | 70% | 78% |
| Moves per minute | 0.1 | 3.4 | 3.6 |
| Degrees turned per minute | 22 | 489 | 266 |
| Metres flown per minute | 0 | 30 | 16 |
| Width of the ball in the picture, pixels | 18 | 17 | 19 |
| Furthest from the planned path, all games | 7 cm | 10 cm | 8 cm |
| Lowest pull in a cable, all games | 38 N | 90 N | 30 N |
| Highest pull in a cable, all games | 223 N | 191 N | 226 N |

Versions before this one moved more and did no better, in the same games. One that swayed over the court with play and turned after the
ball had it in the picture 90% of the time and stood still 48%. One that flew along with the ball had 45% and 48%.

Changes to `above`, 40 games of 1 minute each:

| Change | Ball in the picture | Still | Note |
|---|---|---|---|
| none | 94% | 69% | |
| 70 degree lens instead of 84 | 87% | 69% | a half no longer fits |
| Stations over the middle of the court (y 7.5) | 80% | 36% | has to swing out to turn |
| Turn at half the speed | 90% | 67% | |
| Fly at half the speed | 93% | 58% | turning matters more than flying |
| 5 pictures a second, results 0.22 s late | 93% | 69% | |
| Ball found 40% less often | 94% | 70% | |
| Winches turn 5% less than told | 94% | 69% | |
| Encoder zeros 2 cm off instead of 4 mm | 95% | 70% | up to 32 cm from the planned place, cables up to 220 N |
| Cables three times as stretchy | 94% | 69% | |
| Gimbal angle 1 degree off instead of 0.15, slowly changing | 94% | 13% | the picture wanders all the time |
| 40 spectators | 94% | 69% | |

Rendered pictures, with the real ball and people networks: with `above`, five games of 26 s had the ball in the picture 92 to
100% of the time (mean 97%), the camera still 70%. The ball network found the ball in only 21 to 72% of the pictures where it
could be seen: from above it is small and has the colour of a wooden floor behind it. The players carry it through most of that.

## Known gaps

- The hardware: winches, cables, pulleys, gimbal, lens. All values marked ASSUMED in `overcam/config.py` follow from a choice.
- The pulleys are assumed 8.5 m up, two of them 4.3 m outside the sideline. Measure the gym first; `rig.anchors` and the
  stations go together, and the config is checked at the start.
- Finding the encoder zeros is not part of this. 2 cm is about as bad as it may be.
- The ball network was not trained on pictures from above. That is the first thing to improve.
- When play changes ends the picture swings over at up to 60 deg/s (`director.turn_speed`).
- Fast breaks: it loses the ball for up to 3 s in a typical game, 2 s with `side`.
- Close-ups. The lens doesn't zoom, and the ball is about 19 pixels wide.
