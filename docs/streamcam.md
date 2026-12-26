# Streaming camera

`streamcam/` keeps a basketball game in the picture with a camera that can only turn left and right.
It looks at the pictures and says when to turn and how fast. It is meant for streaming student and
hobby games from the side of the court. It uses the ball network from `rebounder/`.

**Status: tested on simulated games and on rendered pictures only.** It has not seen a real game, and
no motor has been connected. The live mode has been run on a recording in place of a camera.

## How it decides

```text
picture ─► ball network ─► which find is the game ball ─┐
      └──► people network ─► who is playing ────────────┴─► aim ─► when: far enough off? ─► how fast ─► deg/s
```

- **Aim.** Viewers want a picture that stands still. There is one view for each half of the court, and the camera
  holds it while play stays in that half, whatever the ball does.
- **When.** It turns once, when play is on its way to the other half. In between it leaves the view only if the ball
  would go out of the picture.
- **How fast.** In proportion to how far it is off, plus the speed of play, up to 45 deg/s. It goes faster only when
  the ball is at the edge of the picture or lost.
- **Ball hidden.** The players decide which half it is. Players are people who move; spectators mostly stand still.
- **Nothing to follow.** It looks at the other half, then at both ends in turn, then waits at half court and looks again
  every 15 s.
- **Spare balls.** A ball that lies still is not the game ball.

## Using it

```bash
# without a motor: film a game with a camera that stands still and sees the whole court,
# and get the video the turning camera would make
python -m streamcam.app try game.mp4 --wide-hfov 110 -o out.mp4

# live, one JSON line about 30 times a second, also over UDP to the motor's controller
python -m streamcam.app live --camera 0 --udp 192.168.1.50:5006 --config my.yaml
```

`try` can only turn as far as the wide picture reaches: 110 degrees leaves 17 each way for a 75 degree view.
Use a wider camera or a smaller `view.hfov_deg`.

`{"t": 12.3, "speed_dps": -14.2, "turning": true, "pan_deg": 8.1, "aim_deg": -3.0, "why": "ball"}`

`speed_dps` is all the motor needs: turn at this speed until the next line, + is to the right. The motor's
controller has to stop by itself when no line has come for 0.5 s. That is not part of this code.

Setting up: stand at half court, as far back and as high as you can, and start with the camera pointing
straight across. That is 0 degrees. Then set in the config file:

| Setting | What |
|---|---|
| `view.size`, `view.hfov_deg` | Picture size, and how many degrees it shows from side to side. Measure the second |
| `view.tilt_deg` | How far the camera looks down |
| `motor.max_speed_dps`, `max_accel_dps2` | What the motor can do |
| `motor.min_deg`, `max_deg` | Ends of its travel |
| `director.half_court_deg` | How far it has to turn from the middle to show one half of the court. 30 fits a 75 degree lens 6 m behind the sideline, 35 a 60 degree lens |

## Results

40 simulated games of 2 minutes that no setting was tuned on (`python -m streamcam.sim --first 2000`). Camera 6 m
behind the sideline, 2.6 m up, 75 degree lens, 10 pictures a second looked at, two spare balls, 14 spectators.
"First version" followed the players all the time:

| | Never turns | Simply chases the ball | First version | This |
|---|---|---|---|---|
| Turns per minute | 0 | 28 | 18 | **5** |
| Camera stands still | 100% | 58% | 52% | **82%** |
| Degrees turned per minute | 0 | 363 | 453 | **235** |
| Ball in the picture | 55% | 80% | **99%** | 96% |
| Longest time without the ball, mean per game | 7.7 s | 15.6 s | **0.8 s** | 2.0 s |

A steadier picture costs 3% of the time with the ball. The worst of the 40 games had it in the picture 91% of the time.

What it is sensitive to, ball in the picture and turns per minute:

| Change | Ball | Turns |
|---|---|---|
| 60 degree lens (`half_court_deg: 35`) | 92% | 9 |
| Camera only 3 m behind the sideline | 87% | 7 |
| 5 pictures a second instead of 10, results 0.22 s late | 90% | 5 |
| Ball found 40% less often | 94% | 4 |
| Motor turns 10% less than told, no encoder | 95% | 6 |
| Motor of 30 deg/s instead of 60 | 95% | 5 |
| 40 spectators | 96% | 5 |

Rendered games, networks on the pictures and the camera turning by their results, with the retrained network of
PR #24: six games of 24 to 30 s, ball in the picture 91 to 100% (mean 97%), camera still 79% of the time against 38%
for the first version (which had a 60 degree lens). The networks were partly trained on pictures from the same
renderer, so real video will be harder. The players' movements are made up as well.

Time per picture on one core of a cloud server: ball 26 ms (80 ms when it searches everywhere, one picture in ten), people
85 ms (every third picture), so about 60 ms on average. A Raspberry Pi has not been measured and is probably too
slow for 10 a second.

## Known gaps

- Real video. Film a game with a wide camera that stands still (4K if possible, since a part is cut out) and run `try` on it.
- Without an encoder the known direction drifts if the motor doesn't turn exactly as told. A stepper that
  doesn't lose steps is fine; for a DC motor pass the encoder's reading to `StreamCamera.control`.
- Someone dribbling a second ball next to the court can take the camera with them.
- Fast breaks are where it loses the ball, for 2 s on average. Steals near half court are the hardest.
- `view.delay_s` and `motor.delay_s` are guesses.
