"""Runs with no arm or monitor: only the robot and the screen are faked.

    uv run pytest
"""

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import env as env_module  # noqa: E402
from env import MOTORS, Config, ReachEnv, reward  # noqa: E402
from sac import SAC, ReplayBuffer  # noqa: E402

CHECKPOINT = Path(__file__).resolve().parent.parent / "checkpoints" / "pretrained.pt"


class FakeBus:
    def __init__(self):
        self.pos = {m: 0.0 for m in MOTORS}
        self.load, self.temperature = 20, 38

    def sync_read(self, what, normalize=True):
        if what == "Present_Load":
            return {m: self.load for m in MOTORS}
        if what == "Present_Temperature":
            return {m: self.temperature for m in MOTORS}
        if what == "Present_Velocity":
            return {m: 600 for m in MOTORS}
        return dict(self.pos)

    def sync_write(self, what, values):
        self.pos.update(values)

    def enable_torque(self):
        pass


class FakeRobot:
    is_connected = True

    def __init__(self):
        self.bus = FakeBus()

    def send_action(self, action):
        self.bus.pos.update({k.removesuffix(".pos"): v for k, v in action.items()})

    def get_observation(self):
        frame = np.zeros((480, 640, 3), np.uint8)
        frame[220:260, 300:340] = (0, 255, 0)  # a green dot, dead centre
        return {**{f"{m}.pos": v for m, v in self.bus.pos.items()}, "wrist": frame}

    def disconnect(self):
        self.is_connected = False


class FakeScreen:
    dot = (100, 100)

    def new_dot(self, rng):
        return self.dot

    def close(self):
        pass


@pytest.fixture
def make_env(tmp_path, monkeypatch):
    monkeypatch.setattr(env_module, "precise_sleep", lambda s: None)
    home = tmp_path / "home.json"
    home.write_text(json.dumps({m: 0.0 for m in MOTORS}))

    def build(**overrides):
        cfg = Config(home_pose_path=str(home), **{"episode_ticks": 8, **overrides})
        return ReachEnv(cfg, robot=FakeRobot(), screen=FakeScreen())

    return build


def test_reward_prefers_a_centred_dot():
    cfg = Config()
    centred, edge = np.zeros((2, 100, 100, 3), np.uint8)
    centred[45:55, 45:55] = edge[0:10, 0:10] = (0, 255, 0)
    assert reward(centred, cfg)[0] > reward(edge, cfg)[0] > 0
    assert reward(centred, cfg)[1] == pytest.approx(0.01)


def test_episode_shapes_and_action_repeat(make_env):
    env = make_env()
    obs, _ = env.reset()
    assert obs["image"].shape == (48, 48, 9) and obs["state"].shape == (22,)
    decisions, ticks, done = 0, 0, False
    while not done:
        obs, r, terminated, truncated, info = env.step(np.ones(4, np.float32))
        decisions, ticks, done = decisions + 1, ticks + info["ticks"], terminated or truncated
    assert (ticks, decisions) == (8, 4)  # action repeat 2
    # The delta is re-applied every tick: 8 ticks x 2.2 units.
    assert env.robot.bus.pos["shoulder_pan"] == pytest.approx(8 * 2.2)
    assert env.robot.bus.pos["elbow_flex"] <= 94.0  # soft limit


def test_stall_guard_ends_the_episode(make_env):
    env = make_env(episode_ticks=100)
    env.reset()
    env.robot.bus.load = 500
    for _ in range(10):
        _, _, terminated, _, info = env.step(np.zeros(4, np.float32))
        if terminated:
            break
    assert info["stalled"]


def test_garbled_temperature_is_ignored(make_env):
    env = make_env(episode_ticks=200)
    env.reset()
    env.robot.bus.temperature = 150  # a corrupted packet, not a hot motor
    for _ in range(100):
        _, _, terminated, _, info = env.step(np.zeros(4, np.float32))
        assert not terminated


def test_sac_learns_a_step_and_loads_the_pretrained_policy(make_env):
    env = make_env()
    obs, _ = env.reset()
    agent = SAC(obs["image"].shape, 22, 4, "cpu")
    buffer = ReplayBuffer(300, obs["image"].shape, 22, 4)
    for _ in range(200):
        buffer.add(obs, np.zeros(4, np.float32), 1.0, obs, 0.0)
    assert np.isfinite(agent.update(buffer)["critic_loss"])
    agent.load_state_dict(torch.load(CHECKPOINT, map_location="cpu"))
    action = agent.act(obs, deterministic=True)
    assert action.shape == (4,) and np.all(np.abs(action) <= 1)
