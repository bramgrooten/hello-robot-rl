# Hello World of real robot RL

The Hello World of reinforcement learning on a real robot. An SO-101 arm learns
to point its wrist camera at a green dot on a monitor, from pixels, from scratch,
in about an hour. No simulator: every gradient step is paid for in robot time.

<p align="center"><img src="assets/reaching.gif" width="560" alt="The arm reaching for the green dot"></p>

How it came to work, and everything that broke along the way:
[The Hello World of real robot RL](https://bramgrooten.nl/blog/hello-world-of-real-robot-rl) (blog post).

All the code is in `src/`, about 950 lines of Python:

| `src/` | what it does |
|---|---|
| `env.py` | the dot screen, the reward, and a Gymnasium env with the safety guards a real robot needs |
| `sac.py` | Soft Actor-Critic from pixels: conv encoder, spatial softmax, replay buffer |
| `train.py` | the training loop |
| `run_policy.py` | run a trained policy |
| `setup_arm.py` | one-time setup: home pose, screen size, reward check |

## What you need

- An **SO-101 follower arm** (or SO-100), assembled and calibrated with
  [LeRobot](https://github.com/huggingface/lerobot). No leader arm needed.
- A **USB camera on the wrist**, next to the gripper.
- A **second monitor** in front of the arm, for the dot.
- A laptop. Ours is an M3 MacBook; Linux with a GPU should work too.

## Setup

```bash
git clone <this repo> && cd hello-robot-rl
uv sync                                   # installs LeRobot, PyTorch, pygame
uv run lerobot-find-port                  # the arm's serial port
uv run lerobot-calibrate --robot.type=so101_follower --robot.port=PORT --robot.id=follower
```

Then, once:

```bash
uv run src/setup_arm.py screen                # is the dot 5 cm across? if not, pass --screen-width-cm
uv run src/setup_arm.py home --port PORT      # fold the arm by hand, camera facing the screen
uv run src/setup_arm.py reward --port PORT    # move the arm by hand: reward rises near the dot
```

Every episode starts from the home pose, so pick one where the camera sees part
of the screen. Check the wrist camera's orientation while you are at it
(`camera_rotation` in `src/env.py`; ours is mounted upside down).

## Train

```bash
uv run src/train.py --port PORT               # add --wandb to log to Weights & Biases
```

100,000 control ticks, about 1.8 hours including resets. Most runs learn the
task in the first hour; some seeds get stuck around a return of 65. Watch the
`Hz` column: it should stay at 20.0. `Ctrl+C` stops at any time and folds the
arm home. The best policy goes to `runs/seed0/best.pt`.

## Run a policy

```bash
uv run src/run_policy.py runs/seed0/best.pt --port PORT
uv run src/run_policy.py checkpoints/pretrained.pt --port PORT
```

`checkpoints/pretrained.pt` averaged a return of 173 over 100 consecutive
training episodes. It was trained on one particular arm, with its own
calibration, home pose, camera and monitor, so on yours it may do much worse
until you train your own. It is still a quick way to see that everything is
wired up.

## What made it work

Almost none of it was the RL algorithm. In rough order of discovery:

1. **An encoder that sees.** With PyTorch's default init the conv encoder died
   and the policy learned an open-loop sweep. Delta-orthogonal init, frame
   stacking and random-shift augmentation fixed it.
2. **A reward that measures the dot.** Green on grey, not red on white, and a
   centre-weighted pixel count.
3. **Human speed.** The per-tick joint limit comes from teleoperation data;
   faster motion trips the stall guard.
4. **Action repeat 2.** The single biggest win: exploration at 20 Hz is a random
   walk that goes nowhere.
5. **Spatial softmax and proprioception.** The actor gets keypoint coordinates
   and 22 numbers of joint state.
6. **The control period is a deadline.** Gradient updates run inside each 50 ms
   tick, while the arm moves.
7. **Guards that don't lie.** Stall and overheat guards that ignore garbled bus
   reads, bus reconnects, and an arm that is never released mid-reach.
8. **Measure on 100 episodes.** One episode's return has a standard deviation
   of about 70.

## Things that will bite you

- **The screen must stay on.** A locked or sleeping screen hides the dot and
  the arm trains on your wallpaper without any error. On macOS, run under
  `caffeinate -dims`.
- **Cables.** Route the camera cable so it cannot snag on anything; ours tore
  the gripper off.
- **Table edges.** Add per-joint limits in `Config.soft_min` / `soft_max`
  for anything the arm can hit.
- **Never `kill -9` a run.** `Ctrl+C` folds the arm home before releasing the
  torque; a hard kill drops it wherever it is.

## References

- The reward and task: Yuan & Mahmood, [Asynchronous RL for Real-Time Control of Physical Robots](https://arxiv.org/abs/2203.12759), ICRA 2022
- MaDi: Grooten et al., [Learning to Mask Distractions for Generalization in Visual Deep RL](https://arxiv.org/abs/2312.15339), AAMAS 2024
- SAC: Haarnoja et al., [Soft Actor-Critic](https://arxiv.org/abs/1801.01290), ICML 2018
- DrQ: Kostrikov et al., [Image Augmentation Is All You Need](https://arxiv.org/abs/2004.13649), ICLR 2021
- SAC-AE: Yarats et al., [Improving Sample Efficiency in Model-Free RL from Images](https://arxiv.org/abs/1910.01741), AAAI 2021
- Delta-orthogonal init: Xiao et al., [Dynamical Isometry and a Mean Field Theory of CNNs](https://arxiv.org/abs/1806.05393), ICML 2018
- Spatial softmax: Levine et al., [End-to-End Training of Deep Visuomotor Policies](https://jmlr.org/papers/v17/15-522.html), JMLR 2016
- LeRobot: Cadene et al., [LeRobot](https://arxiv.org/abs/2602.22818), ICLR 2026

## License

MIT
