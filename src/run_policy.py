"""Run a trained policy on the arm, without learning.

    uv run src/run_policy.py checkpoints/pretrained.pt --port /dev/tty.usbmodemXXXX

Actions are the policy's mean (deterministic). The arm folds home between
episodes and on exit.
"""

import argparse
import signal
import time

import numpy as np
import torch
from lerobot.utils.robot_utils import precise_sleep

from env import Config, ReachEnv
from sac import SAC
from train import device


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("checkpoint")
    p.add_argument("--port", required=True)
    p.add_argument("--camera", type=int, default=0)
    p.add_argument("--display", type=int, default=None)
    p.add_argument("--screen-width-cm", type=float, default=None)
    p.add_argument("--episodes", type=int, default=5)
    args = p.parse_args()

    cfg = Config(port=args.port, camera=args.camera, display=args.display,
                 screen_width_cm=args.screen_width_cm)
    env = ReachEnv(cfg)
    dev = device()
    agent = SAC(env.observation_space["image"].shape, env.observation_space["state"].shape[0],
                env.action_space.shape[0], dev)
    agent.load_state_dict(torch.load(args.checkpoint, map_location=dev))

    returns = []
    try:
        for episode in range(args.episodes):
            obs, _ = env.reset()
            ret, done = 0.0, False
            while not done:
                t0 = time.perf_counter()
                obs, r, terminated, truncated, info = env.step(agent.act(obs, deterministic=True))
                ret += r
                done = terminated or truncated
                precise_sleep(max(0.0, info["ticks"] / cfg.fps - (time.perf_counter() - t0)))
            returns.append(ret)
            stalled = "  [stalled]" if info["stalled"] else ""
            print(f"episode {episode + 1}: return {ret:.1f}{stalled}")
    finally:
        env.close()
    if returns:
        print(f"mean return {np.mean(returns):.1f} over {len(returns)} episodes")


if __name__ == "__main__":
    signal.signal(signal.SIGINT, signal.default_int_handler)
    try:
        main()
    except KeyboardInterrupt:
        print("\nstopped")
