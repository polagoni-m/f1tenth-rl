"""Classical baselines: the reactive LiDAR policy and the lookahead ("pure pursuit") controller.

LiDAR convention (F1TENTH Gym): 1080 beams over 4.7 rad, index 0 points to the
car's right (-2.35 rad), the last index to the left (+2.35 rad). Positive
steering turns left.
"""

import numpy as np
import pytest

import evaluate_and_plot_baseline
from baseline_reactive import reactive_policy
from pure_pursuit_baseline import SimplePurePursuit

N_RAW = 1080
FOV = 4.7


def state_from_sectors(right, front, left, lidar_dim=108):
    third = lidar_dim // 3
    scan = np.concatenate([np.full(third, right), np.full(third, front), np.full(lidar_dim - 2 * third, left)])
    return np.concatenate([scan, [0.0, 0.0, 0.0]]).astype(np.float32)


# --------------------------------------------------------------------------- reactive policy


def test_reactive_symmetric_scan_drives_straight():
    action = reactive_policy(state_from_sectors(3.0, 10.0, 3.0))
    assert action.dtype == np.float32 and action.shape == (2,)
    assert action[0] == pytest.approx(0.0)


def test_reactive_steers_toward_the_more_open_side():
    # More room on the left (high beam indices) -> positive (left) steering.
    assert reactive_policy(state_from_sectors(1.0, 10.0, 1.2))[0] == pytest.approx(0.2)
    assert reactive_policy(state_from_sectors(1.2, 10.0, 1.0))[0] == pytest.approx(-0.2)


def test_reactive_steering_is_clipped_to_actuator_limit():
    assert reactive_policy(state_from_sectors(0.5, 10.0, 8.0))[0] == pytest.approx(0.4)
    assert reactive_policy(state_from_sectors(8.0, 10.0, 0.5))[0] == pytest.approx(-0.4)


@pytest.mark.parametrize("front, speed", [(1.0, 0.5), (1.99, 0.5), (2.0, 1.0), (4.99, 1.0), (5.0, 2.0), (20.0, 2.0)])
def test_reactive_speed_schedule(front, speed):
    assert reactive_policy(state_from_sectors(3.0, front, 3.0))[1] == pytest.approx(speed)


def test_reactive_policy_copy_in_eval_script_is_identical():
    rng = np.random.default_rng(0)
    for _ in range(20):
        state = np.concatenate([rng.uniform(0, 10, 108), rng.normal(size=3)]).astype(np.float32)
        np.testing.assert_array_equal(reactive_policy(state), evaluate_and_plot_baseline.reactive_policy(state))


# --------------------------------------------------------------------------- lookahead controller


def raw_obs(scan, x=0.0, y=0.0, theta=0.0):
    return {"raw_obs": {"poses_x": [x], "poses_y": [y], "poses_theta": [theta], "scans": [np.asarray(scan, float)]}}


def scan_with_gap_at(idx, base=3.0, gap=9.0):
    scan = np.full(N_RAW, base)
    scan[idx] = gap
    return scan


def test_pure_pursuit_centre_gap_gives_zero_steering():
    ctrl = SimplePurePursuit()
    action = ctrl.act(raw_obs(scan_with_gap_at((N_RAW - 1) // 2 + 1)))
    assert abs(action[0]) < 0.01
    assert action.dtype == np.float32


def test_pure_pursuit_steering_independent_of_pose():
    """The target is placed relative to the car, so world pose must not change the command."""
    ctrl = SimplePurePursuit()
    scan = scan_with_gap_at(600)
    ref = ctrl.act(raw_obs(scan))
    for x, y, th in [(5.0, -2.0, 1.0), (-3.0, 7.0, -2.5), (0.0, 0.0, np.pi - 0.01)]:
        np.testing.assert_allclose(ctrl.act(raw_obs(scan, x, y, th)), ref, atol=1e-5)


def test_pure_pursuit_left_gap_steers_left_and_clips():
    ctrl = SimplePurePursuit()
    assert ctrl.act(raw_obs(scan_with_gap_at(700)))[0] > 0
    assert ctrl.act(raw_obs(scan_with_gap_at(400)))[0] < 0
    # Far-left gap saturates at the 0.4 rad limit.
    assert ctrl.act(raw_obs(scan_with_gap_at(800)))[0] == pytest.approx(0.4)


@pytest.mark.parametrize("front, speed", [(1.5, 0.8), (3.0, 1.2), (6.0, 2.0)])
def test_pure_pursuit_speed_schedule(front, speed):
    scan = np.full(N_RAW, front)
    assert SimplePurePursuit(target_speed=2.0).act(raw_obs(scan))[1] == pytest.approx(speed)


def test_pure_pursuit_only_searches_front_half_of_scan():
    ctrl = SimplePurePursuit()
    scan = np.full(N_RAW, 3.0)
    scan[10] = 30.0  # huge gap behind-right, outside the front sector
    scan[540] = 5.0
    assert abs(ctrl.act(raw_obs(scan))[0]) < 0.01


@pytest.mark.xfail(
    strict=True,
    reason=(
        "SimplePurePursuit maps beam index to angle over [-pi, pi] (a 360-degree scan), "
        "but the F1TENTH Gym LiDAR covers 4.7 rad (270 degrees). Off-centre gaps are "
        "therefore turned into heading errors ~1.34x too large."
    ),
)
def test_pure_pursuit_beam_angle_uses_lidar_field_of_view():
    idx = 562
    true_angle = -FOV / 2 + FOV * idx / (N_RAW - 1)  # ~0.098 rad to the left
    action = SimplePurePursuit().act(raw_obs(scan_with_gap_at(idx)))
    assert action[0] == pytest.approx(1.5 * true_angle, abs=0.01)
