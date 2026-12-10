"""Train SAC on the real arm.

    uv run src/train.py --port /dev/tty.usbmodemXXXX

100k control ticks take about 1.8 hours, resets included; most runs have learned
the task within the first hour. Ctrl+C stops at any time: the arm folds home and
the latest weights are saved.

Writes to runs/<name>/: best.pt (the weights with the highest mean return over
100 consecutive episodes), last.pt, episodes.jsonl and config.json.
"""

import argparse
import dataclasses
import json
import signal
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch
from lerobot.utils.robot_utils import precise_sleep

from env import Config, ReachEnv
from sac import SAC, ReplayBuffer


def device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--port", required=True, help="the follower arm's serial port")
    p.add_argument("--camera", type=int, default=0, help="OpenCV index of the wrist camera")
    p.add_argument("--display", type=int, default=None, help="monitor for the dot")
    p.add_argument("--screen-width-cm", type=float, default=None)
    p.add_argument("--ticks", type=int, default=100_000, help="control ticks to train for")
    p.add_argument("--warmup", type=int, default=2000, help="ticks of random actions first")
    p.add_argument("--updates", type=int, default=2, help="gradient updates per decision")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=None, help="run directory (default runs/seed<N>)")
    p.add_argument("--wandb", action="store_true", help="also log to Weights & Biases")
    args = p.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    cfg = Config(port=args.port, camera=args.camera, display=args.display,
                 screen_width_cm=args.screen_width_cm)
    out = Path(args.out or f"runs/seed{args.seed}")
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(
        {"args": vars(args), "env": dataclasses.asdict(cfg)}, indent=2))

    env = ReachEnv(cfg)
    obs_space = env.observation_space
    image_shape, state_dim = obs_space["image"].shape, obs_space["state"].shape[0]
    action_dim = env.action_space.shape[0]
    agent = SAC(image_shape, state_dim, action_dim, device())
    buffer = ReplayBuffer(args.ticks // cfg.action_repeat + 1, image_shape, state_dim, action_dim)
    run = None
    if args.wandb:
        import wandb
        run = wandb.init(project="hello-robot-rl", dir=str(out),
                         config={**vars(args), **dataclasses.asdict(cfg)})

    # Two clocks: `ticks` counts motor commands at cfg.fps, and is what every
    # schedule here runs on; one decision (one env.step) is action_repeat ticks.
    ticks, episode, best = 0, 0, -np.inf
    recent = deque(maxlen=100)  # one episode's return has an sd of ~70; 100 average it out
    metrics: dict = {}
    per_tick = args.updates / cfg.action_repeat
    due = 0.0

    def on_tick() -> None:
        """Runs right after each motor command, while the arm moves: the gradient
        updates fit in that idle time instead of making the decision run late."""
        nonlocal due, metrics
        if ticks < args.warmup:
            return
        due += per_tick
        while due >= 1:
            due -= 1
            metrics = agent.update(buffer)

    log = (out / "episodes.jsonl").open("a")
    started = time.perf_counter()
    print(f"{args.ticks:,} ticks at {cfg.fps} Hz; Ctrl+C stops and parks the arm")
    try:
        while ticks < args.ticks:
            obs, _ = env.reset()
            episode += 1
            ret, ep_start, done = 0.0, time.perf_counter(), False
            while not done:
                t0 = time.perf_counter()
                action = env.action_space.sample() if ticks < args.warmup else agent.act(obs)
                next_obs, r, terminated, truncated, info = env.step(action, on_tick=on_tick)
                # A stall is a safety stop, not the end of the task, so keep
                # bootstrapping through it. Running out of time is not an end either.
                buffer.add(obs, action, r, next_obs, done=0.0)
                obs, ret, done = next_obs, ret + r, terminated or truncated
                ticks += info["ticks"]
                # The env paced every tick but the last; sleep out the decision so the
                # control rate holds whatever the updates cost.
                precise_sleep(max(0.0, info["ticks"] / cfg.fps - (time.perf_counter() - t0)))

            fps = env.ticks / (time.perf_counter() - ep_start)  # should read 20.0
            record = {"episode": episode, "ticks": ticks, "return": round(ret, 3),
                      "stalled": info["stalled"], "max_load": info["max_load"],
                      "dot": info["dot"], "elapsed_s": round(time.perf_counter() - started, 1),
                      **metrics}
            log.write(json.dumps(record) + "\n")
            log.flush()
            recent.append(ret)
            mean = float(np.mean(recent))
            if len(recent) == recent.maxlen and mean > best:
                best = mean
                torch.save(agent.state_dict(), out / "best.pt")
            print(f"ep {episode:4d}  ticks {ticks:6d}  return {ret:6.1f}  "
                  f"mean100 {mean:6.1f}  {fps:4.1f} Hz"
                  + (f"  alpha {metrics['alpha']:.3f}" if metrics else "")
                  + ("  [stalled]" if info["stalled"] else ""))
            if run is not None:
                run.log({"return": ret, "return_mean100": mean, "fps": fps, **metrics},
                        step=ticks)
    finally:
        torch.save(agent.state_dict(), out / "last.pt")
        log.close()
        env.close()
        if run is not None:
            run.finish()
        print(f"saved {out / 'last.pt'}" + (f"; best mean100 {best:.1f}" if best > -np.inf else ""))


if __name__ == "__main__":
    # A job started in the background ignores SIGINT by default; restore it so
    # Ctrl+C and `kill -INT` always reach the loop and the arm gets parked.
    signal.signal(signal.SIGINT, signal.default_int_handler)
    try:
        main()
    except KeyboardInterrupt:
        print("\nstopped")
