"""The task: point an SO-101's wrist camera at a green dot on a monitor.

Three parts, top to bottom:
  1. DotScreen  - a grey full-screen window with one green dot at a random spot.
  2. reward()   - how much of the camera frame is dot, weighted towards the centre.
  3. ReachEnv   - a Gymnasium env around the arm, with the guards a real robot needs.

Units: joint positions are LeRobot's normalised [-100, 100] over each joint's
calibrated range. One control *tick* is one motor command at `fps`; one *decision*
(one env.step) holds the policy's action for `action_repeat` ticks.
"""

import contextlib
import json
import logging
import sys
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import gymnasium as gym
import numpy as np
import pygame
from lerobot.cameras.configs import Cv2Rotation
from lerobot.cameras.opencv import OpenCVCameraConfig
from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
from lerobot.utils.robot_utils import precise_sleep

MOTORS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]


@dataclass
class Config:
    # --- hardware ---
    port: str = ""                  # e.g. /dev/tty.usbmodemXXXX; find it with `lerobot-find-port`
    robot_id: str = "follower"      # the id you calibrated the arm under
    camera: int = 0                 # OpenCV index of the wrist camera
    camera_rotation: int = 180      # degrees clockwise; ours is mounted upside down
    home_pose_path: str = "home_pose.json"  # written by `uv run src/setup_arm.py home`

    # --- screen ---
    display: int | None = None      # None picks the first external monitor
    screen_width_cm: float | None = None  # None asks macOS; measure it if the dot looks wrong
    dot_cm: float = 5.0
    # Grey, not white: a white screen blew out the camera (38% of the frame at max
    # brightness) and washed out the dot's colour.
    background_rgb: tuple = (160, 160, 160)
    dot_rgb: tuple = (0, 255, 0)

    # --- reward: HSV window for "green", in OpenCV units (H 0-179, S/V 0-255) ---
    # Green, not red: under warm room light, wood, skin and cardboard are all red-ish,
    # and nothing in a normal room is saturated green.
    hue_min: int = 40
    hue_max: int = 85
    sat_min: int = 80
    # Brightness separates the backlit dot (V 150-207) from the gripper fingers that
    # sit in the bottom of every wrist frame (V 61-78).
    val_min: int = 120
    reward_scale: float = 150.0     # centre-weighted reward, see reward()
    reward_clip: float = 4.0

    # --- control ---
    fps: int = 20
    episode_ticks: int = 200        # 10 s at 20 fps
    action_repeat: int = 2          # ticks per decision: the biggest single win
    image_size: int = 48            # the policy's view; the reward uses the full frame
    frame_stack: int = 3
    controlled: tuple = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex")
    # One unit of action moves a joint this far per tick. 2.2 covers 99% of human
    # teleoperation; faster than that and current spikes look like collisions.
    max_delta: float = 2.2
    max_relative_target: float = 5.5  # LeRobot's own per-command clamp, a backstop
    # Per-joint limits inside [-100, 100]. Folded all the way, the elbow pushes into
    # its own arm; holding it there stripped our elbow gearbox. Add limits for
    # anything your table or cables get in the way of.
    soft_min: dict = field(default_factory=dict)
    soft_max: dict = field(default_factory=lambda: {"elbow_flex": 94.0})
    # The return home between episodes bypasses max_delta: only its duration sets
    # its speed. At 1 s it was the most violent motion of the whole run.
    reset_seconds: float = 2.0

    # --- guards ---
    # Present_Load is ~1000 at 100% rated torque. Normal motion peaks under 300;
    # pressing into the table holds above it. 0.5 s of it ends the episode.
    stall_load: int = 320
    stall_ticks: int = 10
    # The half-duplex bus sometimes returns garbage that parses as a number (we saw
    # 62-150 C among steady 36 C readings). Reads above 70 C, where the firmware would
    # already have cut out, are ignored, and a real overheat must last 5 reads in a
    # row (5 s); a garbled read is a one-off.
    max_temp_c: int = 55
    plausible_temp_c: int = 70
    hot_reads: int = 5
    temp_every_ticks: int = 20
    velocity_scale: float = 900.0   # Present_Velocity at training speed peaks ~600


# ---------------------------------------------------------------------------
# 1. The screen


def _macos_screen_width_cm(width_px: int, height_px: int) -> float | None:
    """Physical width the monitor of this resolution reports, if on macOS."""
    if sys.platform != "darwin":
        return None
    try:
        import Quartz
    except ImportError:
        return None
    _, ids, count = Quartz.CGGetActiveDisplayList(16, None, None)
    for d in ids[:count]:
        if (Quartz.CGDisplayPixelsWide(d), Quartz.CGDisplayPixelsHigh(d)) == (width_px, height_px):
            width_mm = Quartz.CGDisplayScreenSize(d).width
            return width_mm / 10 if width_mm > 0 else None
    return None


class DotScreen:
    """A borderless window covering one monitor, showing one dot.

    Borderless rather than true full-screen: macOS moves a full-screen window to its
    own Space and swaps it away as soon as you click another window.
    """

    def __init__(self, cfg: Config):
        self.cfg = cfg
        pygame.display.init()
        sizes = pygame.display.get_desktop_sizes()
        # Index 0 is normally the laptop's own panel; prefer the next one.
        index = cfg.display if cfg.display is not None else (1 if len(sizes) > 1 else 0)
        self.width, self.height = sizes[index]
        width_cm = cfg.screen_width_cm or _macos_screen_width_cm(self.width, self.height)
        if width_cm is None:
            width_cm = self.width / (96 / 2.54)  # the 96 dpi guess
            logging.warning("Screen size unknown; pass --screen-width-cm for a true %g cm dot.",
                            cfg.dot_cm)
        self.radius = max(1, round(cfg.dot_cm / 2 * self.width / width_cm))
        self.surface = pygame.display.set_mode((self.width, self.height), pygame.NOFRAME,
                                               display=index)
        pygame.display.set_caption("hello-robot-rl")
        pygame.mouse.set_visible(False)
        self.dot = None
        self.draw()

    def new_dot(self, rng: np.random.Generator) -> tuple[int, int]:
        r = self.radius + 2
        self.dot = (int(rng.integers(r, self.width - r)), int(rng.integers(r, self.height - r)))
        self.draw()
        return self.dot

    def draw(self) -> None:
        self.surface.fill(self.cfg.background_rgb)
        if self.dot is not None:
            pygame.draw.circle(self.surface, self.cfg.dot_rgb, self.dot, self.radius)
        pygame.display.flip()
        pygame.event.pump()

    def close(self) -> None:
        pygame.mouse.set_visible(True)
        pygame.display.quit()


# ---------------------------------------------------------------------------
# 2. The reward


def dot_mask(rgb: np.ndarray, cfg: Config) -> np.ndarray:
    """Pixels whose colour falls in the dot's HSV window."""
    h, s, v = cv2.split(cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV))
    return (h >= cfg.hue_min) & (h <= cfg.hue_max) & (s >= cfg.sat_min) & (v >= cfg.val_min)


def reward(rgb: np.ndarray, cfg: Config) -> tuple[float, float]:
    """(reward, fraction of the frame that is dot).

    The reward is UR5-VisualReacher's (Yuan & Mahmood 2022): each dot pixel counts
    1/2 - |offset| / size along each axis, so central pixels count most and pixels
    at the border count nothing. The arm is paid for centring the dot, not just
    for seeing it. Their scale saturates at ~2% of the frame; 150 keeps the signal
    going up to ~18%, since our dot can fill the wrist camera.
    """
    mask = dot_mask(rgb, cfg)
    height, width = mask.shape
    ys, xs = np.nonzero(mask)
    if xs.size == 0:
        return 0.0, 0.0
    wx = 0.5 - np.abs(xs - width // 2) / width
    wy = 0.5 - np.abs(ys - height // 2) / height
    r = float(np.sum(wx * wy)) / (width * height) * cfg.reward_scale
    return min(r, cfg.reward_clip), xs.size / mask.size


# ---------------------------------------------------------------------------
# 3. The environment


def make_robot(cfg: Config) -> SO101Follower:
    rotation = Cv2Rotation(-90 if cfg.camera_rotation == 270 else cfg.camera_rotation)
    camera = OpenCVCameraConfig(index_or_path=cfg.camera, width=640, height=480, fps=30,
                                rotation=rotation)
    return SO101Follower(SO101FollowerConfig(
        port=cfg.port, id=cfg.robot_id, cameras={"wrist": camera},
        max_relative_target=cfg.max_relative_target, use_degrees=False,
    ))


class ReachEnv(gym.Env):
    """Observation: {"image": HxWx(3*stack) uint8, "state": 22 floats}.
    Action: one position delta per controlled joint, in [-1, 1].

    The state is 6 joint positions, the 6 from the previous decision, 6 servo
    velocities and the previous action (4), all scaled to about [-1, 1].
    """

    def __init__(self, cfg: Config, robot=None, screen=None):
        self.cfg = cfg
        self.robot = robot if robot is not None else make_robot(cfg)
        self.screen = screen if screen is not None else DotScreen(cfg)
        if not self.robot.is_connected:
            self._connect()
        path = Path(cfg.home_pose_path)
        if not path.is_file():
            raise SystemExit(f"No {path}: record one with `uv run src/setup_arm.py home`.")
        self.home = json.loads(path.read_text())

        n = len(cfg.controlled)
        self.action_space = gym.spaces.Box(-1.0, 1.0, (n,), np.float32)
        size, channels = cfg.image_size, 3 * cfg.frame_stack
        self.observation_space = gym.spaces.Dict({
            "image": gym.spaces.Box(0, 255, (size, size, channels), np.uint8),
            "state": gym.spaces.Box(-1.0, 1.0, (3 * len(MOTORS) + n,), np.float32),
        })
        self.frames = deque(maxlen=cfg.frame_stack)
        self.target: dict[str, float] = {}
        self.prev_pos = None
        self.prev_action = np.zeros(n, np.float32)
        self.velocity = np.zeros(len(MOTORS), np.float32)
        self.ticks = self.stall = self.hot = self.temp = 0

    # --- bus I/O, each call tolerant of a flaky half-duplex serial link ---

    def _connect(self) -> None:
        # connect() writes to all six motors and LeRobot does not retry writes, so
        # one garbled packet aborts it. Retry, dropping any half-open connection.
        for attempt in range(4):
            try:
                if self.robot.is_connected:
                    with contextlib.suppress(Exception):
                        self.robot.disconnect()
                self.robot.connect()
                return
            except (ConnectionError, OSError) as error:
                if attempt == 3:
                    raise
                logging.warning("Connect failed (%s), retrying", error)
                precise_sleep(1.0)

    def _recover(self, error: Exception) -> None:
        """The USB link occasionally drops mid-run. Reconnecting costs a second;
        not doing it costs the night."""
        logging.warning("Bus dropped (%s); reconnecting", error)
        precise_sleep(1.0)
        self._connect()
        # The arm may have moved while the link was down: aim at where it is now.
        here = self.robot.bus.sync_read("Present_Position")
        self.robot.bus.sync_write("Goal_Position", here)
        self.target = {k: float(v) for k, v in here.items()}

    def _read(self) -> dict:
        for attempt in range(5):
            try:
                return self.robot.get_observation()
            except (ConnectionError, OSError) as error:
                if attempt == 4:
                    raise
                self._recover(error)
            except TimeoutError:  # a stale camera frame; the camera thread was starved
                if attempt == 4:
                    raise
                precise_sleep(0.05)
        raise AssertionError("unreachable")

    def _send(self) -> None:
        command = {f"{k}.pos": v for k, v in self.target.items()}
        try:
            self.robot.send_action(command)
        except (ConnectionError, OSError) as error:
            self._recover(error)
            self.robot.send_action(command)

    def _sync_read(self, what: str) -> dict:
        """A best-effort read for guards and proprioception: {} on a dropped packet."""
        try:
            return self.robot.bus.sync_read(what, normalize=False)
        except Exception:
            return {}

    # --- observation ---

    def _observe(self, raw: dict) -> dict:
        pos = np.array([raw[f"{m}.pos"] for m in MOTORS], np.float32) / 100
        if self.prev_pos is None:
            self.prev_pos = pos
        vel = self._sync_read("Present_Velocity")
        if vel:  # a dropped packet keeps the last reading rather than claiming a stop
            self.velocity = np.array([vel.get(m, 0) for m in MOTORS], np.float32)
        state = np.concatenate([
            pos, self.prev_pos, np.clip(self.velocity / self.cfg.velocity_scale, -1, 1),
            self.prev_action,
        ]).astype(np.float32)
        self.prev_pos = pos

        size = self.cfg.image_size
        frame = cv2.resize(raw["wrist"], (size, size), interpolation=cv2.INTER_AREA)
        if not self.frames:
            self.frames.extend([frame] * self.cfg.frame_stack)
        else:
            self.frames.append(frame)
        return {"image": np.concatenate(self.frames, axis=2), "state": state}

    # --- motion ---

    def _go_home(self) -> None:
        """A straight line in joint space to the home pose, over reset_seconds."""
        try:
            here = self.robot.bus.sync_read("Present_Position")
        except (ConnectionError, OSError) as error:
            self._recover(error)
            here = self.robot.bus.sync_read("Present_Position")
        names = list(here)
        start = np.array([here[k] for k in names], np.float32)
        goal = np.array([self.home.get(k, 0.0) for k in names], np.float32)
        for a in np.linspace(0, 1, max(2, round(self.cfg.reset_seconds * self.cfg.fps))):
            self.robot.bus.sync_write("Goal_Position", dict(zip(names, start + a * (goal - start),
                                                               strict=True)))
            precise_sleep(1 / self.cfg.fps)
        self.target = {k: float(self.home.get(k, 0.0)) for k in names}

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self._go_home()
        self.screen.new_dot(self.np_random)
        self.ticks = self.stall = 0
        self.frames.clear()
        self.prev_pos = None
        self.prev_action[:] = 0
        self.velocity[:] = 0
        return self._observe(self._read()), {}

    def _tick(self, action: np.ndarray, on_tick, pace: bool):
        start = time.perf_counter()
        for joint, delta in zip(self.cfg.controlled, action * self.cfg.max_delta, strict=True):
            lo = self.cfg.soft_min.get(joint, -100.0)
            hi = self.cfg.soft_max.get(joint, 100.0)
            self.target[joint] = float(np.clip(self.target[joint] + float(delta), lo, hi))
        self._send()
        # The command is out, and the arm needs the rest of the period to get there.
        # That idle time is where the learner does its gradient updates.
        if on_tick is not None:
            on_tick()
        if pace:
            precise_sleep(max(0.0, 1 / self.cfg.fps - (time.perf_counter() - start)))
        self.ticks += 1
        raw = self._read()
        r, fraction = reward(raw["wrist"], self.cfg)

        # Stall guard: sustained load means the arm is pushing against something.
        loads = self._sync_read("Present_Load")
        max_load = max((abs(int(v)) for v in loads.values()), default=0)
        self.stall = self.stall + 1 if max_load >= self.cfg.stall_load else 0
        # Overheat guard, sampled: temperature changes over minutes, not ticks.
        if self.ticks % self.cfg.temp_every_ticks == 1:
            temps = self._sync_read("Present_Temperature")
            hottest = max((int(v) for v in temps.values()), default=0)
            if 0 < hottest <= self.cfg.plausible_temp_c:
                self.temp = hottest
            self.hot = self.hot + 1 if self.temp >= self.cfg.max_temp_c else 0

        info = {"dot_fraction": fraction, "max_load": max_load, "temperature": self.temp,
                "stalled": self.stall >= self.cfg.stall_ticks,
                "overheated": self.hot >= self.cfg.hot_reads, "dot": self.screen.dot}
        return raw, r, info

    def step(self, action, on_tick=None):
        """Apply `action` for action_repeat ticks; return the summed reward.

        The delta is re-applied every tick, so one decision moves a joint up to
        action_repeat * max_delta while the per-tick speed limit is unchanged.
        `on_tick` runs right after each motor command, inside the control period.
        The last tick is left unpaced: the caller sleeps out the decision.
        """
        action = np.clip(np.asarray(action, np.float32), -1, 1)
        total, ticks = 0.0, 0
        for i in range(self.cfg.action_repeat):
            raw, r, info = self._tick(action, on_tick, pace=i < self.cfg.action_repeat - 1)
            total += r
            ticks += 1
            # Stalls and overheating end the episode; the reset then folds the arm
            # home, which lifts it off whatever it was pushing on and lets it cool.
            terminated = info["stalled"] or info["overheated"]
            truncated = self.ticks >= self.cfg.episode_ticks
            if terminated or truncated:
                break
        self.prev_action = action
        info["ticks"] = ticks
        return self._observe(raw), total, terminated, truncated, info

    def close(self) -> None:
        """Fold home under torque, then release. Never let go of the arm mid-reach:
        with the torque off it drops under its own weight."""
        if self.robot.is_connected:
            try:
                here = self.robot.bus.sync_read("Present_Position")
                # Aim at where the arm is *before* enabling torque, or it snaps to a
                # stale goal at full speed.
                self.robot.bus.sync_write("Goal_Position", here)
                self.robot.bus.enable_torque()
                self._go_home()
            except Exception:
                logging.exception("COULD NOT PARK THE ARM - releasing it where it is.")
            finally:
                with contextlib.suppress(Exception):
                    self.robot.disconnect()
        self.screen.close()
