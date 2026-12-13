"""F110SB3Env: Gymnasium API, spaces and action scaling seen by Stable-Baselines3."""

import numpy as np
import pytest

import fake_f110
from f110_sb3_env import F110SB3Env


@pytest.fixture
def env():
    e = F110SB3Env()
    yield e
    e.close()


def test_spaces_match_readme(env):
    assert env.observation_space.shape == (111,)
    assert env.observation_space.dtype == np.float32
    np.testing.assert_allclose(env.action_space.low, [-0.4, 0.0])
    np.testing.assert_allclose(env.action_space.high, [0.4, 3.0])


def test_reset_uses_gymnasium_signature(env):
    out = env.reset(seed=0)
    assert isinstance(out, tuple) and len(out) == 2
    obs, info = out
    assert obs.shape == (111,) and obs.dtype == np.float32
    assert info["collision"] == 0


def test_step_returns_five_tuple_and_never_truncates(env):
    env.reset()
    obs, reward, terminated, truncated, info = env.step(np.array([0.0, 1.0], dtype=np.float32))
    assert obs.shape == (111,)
    assert isinstance(reward, float)
    assert terminated is False and truncated is False
    assert set(info) >= {"collision", "speed", "lap_time", "lap_count"}


def test_terminated_on_collision(env):
    env.reset()
    for _ in range(2000):
        _, reward, terminated, truncated, info = env.step(np.array([-0.4, 3.0], dtype=np.float32))
        if terminated:
            break
    assert terminated and not truncated
    assert info["collision"] == 1
    assert reward < -9.0


def test_actions_reach_simulator_unscaled(env):
    """The policy acts directly in physical units (rad, m/s); no rescaling layer."""
    env.reset()
    env.step(np.array([-0.25, 2.5], dtype=np.float32))
    np.testing.assert_allclose(fake_f110.make.last_env.actions[-1], [[-0.25, 2.5]], rtol=1e-6)


def test_straight_driving_observations_are_inside_observation_space(env):
    obs, _ = env.reset()
    assert env.observation_space.contains(obs)
    for _ in range(50):
        obs, *_ = env.step(np.array([0.0, 2.0], dtype=np.float32))
    assert env.observation_space.contains(obs)


@pytest.mark.xfail(
    strict=True,
    reason=(
        "observation_space is Box(low=0.0, high=100.0) for all 111 dims, but the last "
        "two dims are lateral velocity vy and yaw rate wz, which are negative when the "
        "car turns right. Observations then fall outside the declared space. SB3 MLP "
        "policies do not clip or normalise by these bounds, so trained results are not "
        "affected, but SB3's check_env can reject the env."
    ),
)
def test_right_turn_observation_is_inside_observation_space(env):
    env.reset()
    for _ in range(20):
        obs, *_ = env.step(np.array([-0.3, 2.0], dtype=np.float32))
    assert obs[110] < 0  # yaw rate is negative while turning right
    assert env.observation_space.contains(obs)
