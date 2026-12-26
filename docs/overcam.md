# Overhead camera

`overcam/` films a basketball game with a camera that hangs on four cables over the court, like a Skycam. It works
out from the pictures where play is, and says how fast each of the four winches has to turn and how fast the camera
has to pan and tilt. It uses the ball network from `rebounder/` and the ball tracking from `streamcam/`.

**Status: simulation only.** No winch, cable, gimbal or real picture has been part of any test.

## What it does

- **It hangs over the court behind the attack and looks at the basket.** One such picture for each half of the court.
- **It goes from side to side with play**, up to 4 m from the middle, but only when play is more than 2 m off where it
  hangs. Small moves of play don't move it.
- **One flight when play changes ends.** It starts when the players, or the ball, are on their way to the other half, not
  when they get there. The camera goes out to the near sideline and turns there, so play passes in front of it. If it
  turned over the middle, play would pass under it, where it cannot follow.
- **It turns in between only if the ball leaves the picture**, just far enough to have it back, and returns after.
- **Nobody in the picture:** the other half, then a wide picture from half court, then each half once, then it waits at
  the wide one and looks again every half minute.

By default it hangs 6.8 m up, 4.5 m behind the half court line as seen from the basket it looks at.

### Two styles

`director.style` picks where it hangs:

- `above` (default): as described here.
- `side`: 2 m outside the sideline, looking across the court. The two pictures are mirror images, left stays left for the
  viewer, and it never goes from side to side.

`side` is steadier and loses the ball less often, because a change of ends takes a third of the turning and nobody passes
under the camera. `above` shows the play towards the basket, and the ball is nearly as large in the picture. See the results.

## How it works

```text
picture ─► ball network ───► which find is the game ball ─┐
      └──► people network ─► where they stand on court ───┴─► director: hang where, look at what
                                                                 │
   winch encoders, cable pull ─► where the camera is ─┐          ▼
                                                      ├─► smooth flight ─► 4 cable speeds
                                          gimbal ─────┴──────────────────► pan and tilt speed
```

- `director.py` picks the picture. Players are placed on the court by their feet, so spectators don't count. A ball that lies next to
  the court, or that is 9 m from the middle of the players, is not the game ball.
- `rig.py` turns a movement into cable speeds, and cable lengths into a place. Four cables pull on a camera that three could hold.
  The spare pull is used to keep all of them tight, between 15 and 400 N.
- `camera.py` puts it together. Pictures may be slow (10 a second); the motors get new speeds 50 times a second.
- The pan and tilt aim at a point on the court, so they make up for the flight and for swinging. While `above` flies, they
  hold a direction instead: a point that moves over the court would pass under the camera and make it spin.

```python
cam = OverheadCamera(load_config("my.yaml"))
cam.see(t, picture)                                              # in one thread, for every picture
cmd = cam.control(t, Sensors(paid_out, tension, pan, tilt))      # in another, 50 times a second
cmd.line_speeds, cmd.pan_dps, cmd.tilt_dps                       # m/s for each winch (+ lets out), deg/s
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

| | Never moves | Flies along with the ball | `side` | `above` |
|---|---|---|---|---|
| Ball in the picture | 52% | 45% | 96% | 90% |
| Longest time without the ball, mean per game | 8.5 s | 24.3 s | 1.6 s | 3.0 s |
| Players in the picture | 58% | 42% | 95% | 89% |
| Camera neither flies nor turns | 98% | 48% | 67% | 48% |
| Camera does not turn | 98% | 49% | 68% | 71% |
| Moves per minute | 3.0 | 3.6 | 8.1 | 3.2 |
| Degrees turned per minute | 25 | 552 | 388 | 768 |
| Metres flown per minute | 0 | 40 | 15 | 60 |
| Width of the ball in the picture, pixels | 18 | 21 | 19 | 17 |
| Furthest from the planned path, all games | 7 cm | 13 cm | 8 cm | 13 cm |
| Lowest pull in a cable, all games | 42 N | 20 N | 30 N | 60 N |
| Highest pull in a cable, all games | 253 N | 253 N | 251 N | 219 N |

A camera that never moves still scores 3 moves a minute, from the noise of its sensors. The first two hang beside the court.

`above` loses the ball mostly while it turns round: a change of ends takes it about 180 degrees, `side` about 60.
A camera at the same places that knew where everybody is had the ball in the picture 94 to 95% of the time (10 games),
so about half of what is missing comes from deciding too late.

Changes to `above`, 40 games of 1 minute each:

| Change | Ball in the picture | Still | Note |
|---|---|---|---|
| none | 91% | 48% | |
| 70 degree lens instead of 84 | 88% | 37% | a half no longer fits |
| Stays in the middle (`sway` 0) | 91% | 51% | going side to side is for the look of it, it doesn't find the ball more often |
| 1.3 m lower | 91% | 48% | cables down to 13 N |
| 5 pictures a second, results 0.22 s late | 88% | 49% | |
| Ball found 40% less often | 90% | 49% | |
| Fly at half the speed | 91% | 47% | turning matters more than flying |
| Winches turn 5% less than told | 91% | 46% | |
| Encoder zeros 2 cm off instead of 4 mm | 90% | 47% | up to 31 cm from the planned place, cables up to 264 N |
| Cables three times as stretchy | 91% | 48% | |
| Gimbal angle 1 degree off instead of 0.15, slowly changing | 90% | 9% | the picture wanders all the time |
| 40 spectators | 92% | 47% | |

`side` reacted much the same in an earlier version, except for the lens (95% to 85%) and when it hung 1 m inside the
sideline (82%).

Rendered pictures, with the real ball and people networks: with `above`, five games of 26 s had the ball in the picture 86 to
100% of the time (mean 94%), the camera still 46%. One of them was first at 65%, and was used to fix how a wrong change of half is
handled. The ball network found the ball in only 17 to 63% of the pictures where it could be seen: from above it is small and has
the colour of a wooden floor behind it. The players carry it through most of that. An earlier version of `side` had 87 to 99%.

## Known gaps

- The hardware: winches, cables, pulleys, gimbal, lens. All values marked ASSUMED in `overcam/config.py` follow from a choice.
- The pulleys are assumed 8.5 m up, two of them 4.3 m outside the sideline. Measure the gym first; `rig.anchors` and the
  two pictures (`director.above_eye`, `director.above_aim`) go together, and the config is checked at the start.
- Finding the encoder zeros is not part of this. 2 cm is about as bad as it may be.
- The ball network was not trained on pictures from above. That is the first thing to improve.
- On a fast break the picture swings over at up to 90 deg/s. A lower `director.turn_speed` (`aim_speed` for `side`) is calmer but loses the ball for longer.
- Fast breaks: it loses the ball for up to 3 s in a typical game, 1.6 s with `side`.
- Close-ups. The lens doesn't zoom, and the ball is about 19 pixels wide.
