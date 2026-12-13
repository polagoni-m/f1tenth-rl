"""F110GymWrapper: observation processing, reward, termination and action plumbing."""

import numpy as np
import pytest

import fake_f110
from f110_wrapper import F110GymWrapper


def make_obs(scan, vx=0.0, vy=0.0, wz=0.0, collision=0):
    return {
        "scans": [np.asarray(scan, dtype=float)],
        "linear_vels_x": [vx],
        "linear_vels_y": [vy],
        "ang_vels_z": [wz],
        "collisions": [collision],
        "lap_times": [0.0],
        "lap_counts": [0],
    }


@pytest.fixture
def wrapper():
    w = F110GymWrapper(lidar_dim=108)
    yield w
    w.close()


def test_process_obs_downsamples_1080_beams_to_108_evenly(wrapper):
    scan = np.arange(1080, dtype=float)
    state = wrapper._process_obs(make_obs(scan, vx=1.5, vy=-0.1, wz=0.3))

    expected_idx = np.linspace(0, 1079, 108).astype(int)
    assert state.shape == (111,)
    assert state.dtype == np.float32
    np.testing.assert_array_equal(state[:108], expected_idx.astype(np.float32))
    # First and last beams are kept, spacing is ~10 beams.
    assert state[0] == 0 and state[107] == 1079
    assert set(np.diff(expected_idx)) <= {10, 11}
    # Ego features appended in order vx, vy, wz.
    np.testing.assert_allclose(state[108:], [1.5, -0.1, 0.3], rtol=1e-6)


@pytest.mark.parametrize("lidar_dim", [27, 54, 216])
def test_process_obs_respects_lidar_dim(lidar_dim):
    w = F110GymWrapper(lidar_dim=lidar_dim)
    state = w._process_obs(make_obs(np.ones(1080)))
    assert state.shape == (lidar_dim + 3,)


def test_reset_places_car_at_origin_and_reports_extras(wrapper):
    state, extra = wrapper.reset()
    env = fake_f110.make.last_env
    np.testing.assert_array_equal(env.reset_poses[-1], [[0.0, 0.0, 0.0]])
    assert state.shape == (111,)
    assert extra["collision"] == 0
    assert extra["speed"] == 0.0
    assert {"lap_time", "lap_count", "raw_obs", "env_info"} <= set(extra)


def test_step_reshapes_action_to_single_agent_batch(wrapper):
    wrapper.reset()
    wrapper.step([0.1, 2.0])
    sent = fake_f110.make.last_env.actions[-1]
    assert sent.shape == (1, 2)
    assert sent.dtype == np.float32
    np.testing.assert_allclose(sent, [[0.1, 2.0]])


def test_reward_is_point_one_times_forward_speed(wrapper):
    wrapper.reset()
    for _ in range(30):
        state, reward, done, extra = wrapper.step(np.array([0.0, 2.0]))
    assert not done
    assert extra["speed"] > 0
    assert reward == pytest.approx(0.1 * extra["speed"])
    assert state[108] == pytest.approx(extra["speed"])


def test_collision_gives_minus_ten_and_terminates(wrapper):
    wrapper.reset()
    env = fake_f110.make.last_env
    done = False
    for _ in range(2000):
        state, reward, done, extra = wrapper.step(np.array([0.4, 3.0]))  # turn into the wall
        if done:
            break
    assert done
    assert extra["collision"] == 1
    assert reward == pytest.approx(0.1 * extra["speed"] - 10.0)
    assert env._collided()


def test_simulator_done_is_passed_through_without_penalty(wrapper):
    wrapper.reset()
    fake_f110.make.last_env.force_done = True  # e.g. lap limit reached in f110_gym
    _, reward, done, extra = wrapper.step([0.0, 1.0])
    assert done
    assert extra["collision"] == 0
    assert reward == pytest.approx(0.1 * extra["speed"])
    assert reward >= 0
