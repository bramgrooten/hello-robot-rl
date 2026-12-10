"""One-time setup, after calibrating the arm with LeRobot.

    uv run src/setup_arm.py home   --port /dev/tty.usbmodemXXXX   # record the home pose
    uv run src/setup_arm.py screen                                # check the dot's size
    uv run src/setup_arm.py reward --port /dev/tty.usbmodemXXXX   # move it, watch the reward

home: the torque goes off, you fold the arm into its rest pose with the wrist
camera looking at the screen, and press Enter. Every episode starts here, so the
camera should see part of the screen from it.
"""

import argparse
import json
import time

import numpy as np

from env import Config, DotScreen, make_robot, reward


def record_home(cfg: Config) -> None:
    screen = DotScreen(cfg)
    screen.dot = (screen.width // 2, screen.height // 2)  # something to aim at
    screen.draw()
    robot = make_robot(cfg)
    robot.connect()
    try:
        robot.bus.disable_torque()
        input("Torque is off. Fold the arm into its rest pose, camera facing the screen, "
              "then press Enter ...")
        pose = {k: float(v) for k, v in robot.bus.sync_read("Present_Position").items()}
    finally:
        robot.disconnect()
        screen.close()
    with open(cfg.home_pose_path, "w") as f:
        json.dump(pose, f, indent=2)
    print(f"saved {cfg.home_pose_path}: " + ", ".join(f"{k} {v:+.1f}" for k, v in pose.items()))


def show_screen(cfg: Config) -> None:
    screen = DotScreen(cfg)
    screen.dot = (screen.width // 2, screen.height // 2)
    screen.draw()
    print(f"The dot should be {cfg.dot_cm} cm across ({2 * screen.radius} px). If it is not, "
          "measure your screen's width and pass --screen-width-cm. Closing in 10 s.")
    time.sleep(10)
    screen.close()


def watch_reward(cfg: Config) -> None:
    screen = DotScreen(cfg)
    screen.new_dot(np.random.default_rng())
    robot = make_robot(cfg)
    robot.connect()
    robot.bus.disable_torque()
    print("Torque is off: move the arm by hand. Ctrl+C to stop (support the arm first).")
    try:
        while True:
            r, fraction = reward(robot.get_observation()["wrist"], cfg)
            print(f"\rreward {r:5.3f}   dot fills {fraction:6.2%} of the frame", end="")
            time.sleep(0.1)
    except KeyboardInterrupt:
        print()
    finally:
        robot.disconnect()
        screen.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=("home", "screen", "reward"))
    p.add_argument("--port", default="")
    p.add_argument("--camera", type=int, default=0)
    p.add_argument("--display", type=int, default=None)
    p.add_argument("--screen-width-cm", type=float, default=None)
    args = p.parse_args()
    cfg = Config(port=args.port, camera=args.camera, display=args.display,
                 screen_width_cm=args.screen_width_cm)
    {"home": record_home, "screen": show_screen, "reward": watch_reward}[args.command](cfg)
