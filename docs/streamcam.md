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

- **Aim.** Following the ball itself swings the picture with every pass. The camera frames the players
  instead, and moves over only as far as needed to keep the ball well inside the picture.
- **When.** It stands still until the aim is 30% of half a picture off. Then it turns in one go until it is within 10%.
- **How fast.** In proportion to how far it is off, plus the speed of play itself on a fast break, within the
  motor's speed and acceleration. It hurries when the ball gets near the edge.
- **Ball hidden.** It follows the players. Players are people who move; spectators mostly stand still.
- **Nothing to follow.** It looks at both ends of the court, then waits at half court and looks again every 15 s.
- **Spare balls.** A ball that lies still is not the game ball.

## Using it

```bash
# without a motor: film a game with a camera that stands still and sees the whole court,
# and get the video the turning camera would make
python -m streamcam.app try game.mp4 --wide-hfov 110 -o out.mp4

# live, one JSON line about 30 times a second, also over UDP to the motor's controller
python -m streamcam.app live --camera 0 --udp 192.168.1.50:5006 --config my.yaml
```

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
| `director.search_deg` | Where it points to show one half of the court |

## Results

40 simulated games of 2 minutes that no setting was tuned on (`python -m streamcam.sim`). Camera 6 m behind the
sideline, 2.6 m up, 60 degree lens, 10 pictures a second looked at, two spare balls, 14 spectators:

| | Never turns | Simply chases the ball | This |
|---|---|---|---|
| Ball in the picture | 39% | 77% | **96%** |
| Longest time without the ball, mean per game | 11.9 s | 16.6 s | **2.3 s** |
| Players in the picture | 45% | 71% | **89%** |
| Changes of direction per minute | 0 | 20 | 17 |

The worst of the 40 games had the ball in the picture 90% of the time.

What it is sensitive to, ball in the picture:

| Change | |
|---|---|
| 75 degree lens | 98% |
| Camera only 3 m behind the sideline | 87% |
| 5 pictures a second instead of 10, results 0.22 s late | 85% |
| Ball found 40% less often | 92% |
| Motor turns 10% less than told, no encoder | 92% |
| Motor of 30 deg/s instead of 60 | 94% |
| 40 spectators | 95% |

Rendered games, 30 s each, networks on the pictures and the camera turning by their results: ball in the picture
94.8 to 99.6% in six games (mean 97.5%) with the retrained network of PR #24. With the network on the
`rebound-tracking` branch: 93.3 and 96.7% in two of the same games, against 95.9 and 94.8%. The networks were partly trained on pictures
from the same renderer, so real video will be harder. The players' movements are made up as well.

Time per picture on one core of a cloud server: ball 26 ms (80 ms when it searches everywhere, one picture in ten), people
85 ms (every third picture), so about 60 ms on average. A Raspberry Pi has not been measured and is probably too
slow for 10 a second.

## Known gaps

- Real video. Film a game with a wide camera that stands still (4K if possible, since a part is cut out) and run `try` on it.
- Without an encoder the known direction drifts if the motor doesn't turn exactly as told. A stepper that
  doesn't lose steps is fine; for a DC motor pass the encoder's reading to `StreamCamera.control`.
- Someone dribbling a second ball next to the court can take the camera with them.
- Fast breaks are where it still loses the ball for a second or two.
- `view.delay_s` and `motor.delay_s` are guesses.
