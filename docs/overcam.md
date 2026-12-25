# Overhead camera

`overcam/` films a basketball game with a camera that hangs on four cables over the court, like a Skycam. It works
out from the pictures where play is, and says how fast each of the four winches has to turn and how fast the camera
has to pan and tilt. It uses the ball network from `rebounder/` and the ball tracking from `streamcam/`.

**Status: simulation only.** No winch, cable, gimbal or real picture has been part of any test.

## What it does

- **One steady picture for each half of the court.** While play stays in a half, the camera hangs still.
- **One flight when play changes ends.** It flies along the sideline and turns as it goes. It starts when the players,
  or the ball, are on their way to the other half, not when they get there.
- **It turns in between only if the ball leaves the picture**, just far enough to have it back, and returns after.
- **It stays over the same side of the court**, so left stays left for the viewer.
- **Nobody in the picture:** the other half, then a wide picture from half court, then each half once, then it waits at
  the wide one and looks again every half minute.

The two pictures are mirror images. By default the camera hangs 2 m outside the sideline, 6.8 m up and 2 m past half
court. The far players are then 15 m away and nobody passes under the camera. Over the court itself (1 m inside
the line) the same camera had the ball in the picture 82% of the time instead of 95%: play that runs below it is lost.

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
- The pan and tilt aim at a point on the court, so they make up for the flight and for swinging.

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

| | Never moves | Flies along with the ball | This |
|---|---|---|---|
| Ball in the picture | 52% | 46% | 95% |
| Longest time without the ball, mean per game | 8.5 s | 23.4 s | 1.9 s |
| Players in the picture | 58% | 42% | 94% |
| Camera stands still | 98% | 48% | 66% |
| Moves per minute | 3.0 | 3.7 | 8.6 |
| Degrees turned per minute | 25 | 562 | 391 |
| Metres flown per minute | 0 | 40 | 15 |
| Furthest from the planned path, all games | 7 cm | 13 cm | 8 cm |
| Lowest pull in a cable, all games | 42 N | 20 N | 31 N |
| Highest pull in a cable, all games | 253 N | 253 N | 251 N |

A camera that never moves still scores 3 moves a minute, from the noise of its sensors.

Changes, 40 games of 1 minute each:

| Change | Ball in the picture | Still | Note |
|---|---|---|---|
| none | 95% | 65% | |
| 70 degree lens instead of 84 | 85% | 44% | a half no longer fits |
| Camera 1 m inside the sideline | 82% | 54% | |
| 5 pictures a second, results 0.22 s late | 93% | 76% | |
| Ball found 40% less often | 94% | 75% | |
| Fly at half the speed | 95% | 64% | turning matters more than flying |
| Winches turn 5% less than told | 95% | 65% | |
| Encoder zeros 2 cm off instead of 4 mm | 95% | 64% | up to 30 cm from the planned place, cables up to 301 N |
| Cables three times as stretchy | 95% | 60% | the camera trembles after flights |
| Gimbal angle 1 degree off instead of 0.15, slowly changing | 94% | 13% | the picture wanders all the time |
| 40 spectators | 95% | 65% | |

Rendered pictures, with the real ball and people networks: five games of 24 to 26 s had the ball in the picture 87 to
99% of the time (mean 93%), the camera still 56%. One of them was also used to fix how spare balls are handled. The ball network
found the ball in only 10 to 74% of the pictures where it could be seen: from above it is small and has the colour of a
wooden floor behind it. The players carry it through most of that.

## Known gaps

- The hardware: winches, cables, pulleys, gimbal, lens. All values marked ASSUMED in `overcam/config.py` follow from a choice.
- The pulleys are assumed 8.5 m up, two of them 4.3 m outside the sideline. Measure the gym first; `rig.anchors` and the
  two pictures (`director.eye`, `director.aim`) go together, and the config is checked at the start.
- Finding the encoder zeros is not part of this. 2 cm is about as bad as it may be.
- The ball network was not trained on pictures from above. That is the first thing to improve.
- On a fast break the picture swings over at up to 90 deg/s. A lower `director.aim_speed` is calmer but loses the ball for longer.
- Fast breaks: it loses the ball for up to 2 s in a typical game.
- Close-ups. The lens doesn't zoom, and the ball is about 19 pixels wide.
