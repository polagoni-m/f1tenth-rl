"""Regression checks on the committed evaluation logs in plots/*.npy.

These tie the README results table to the per-step reward/speed arrays saved by
the evaluate_and_plot_*.py scripts, and check that the logs are consistent
with the reward function in f110_wrapper.py.
"""

import numpy as np
import pytest

import compare_all

RUNS = ["baseline", "pure_pursuit", "ppo", "sac"]


@pytest.fixture(scope="module")
def logs(request):
    plots = request.config.rootpath / "plots"
    return {
        name: (np.load(plots / f"{name}_rewards.npy"), np.load(plots / f"{name}_speeds.npy"))
        for name in RUNS
    }


@pytest.mark.parametrize("name", RUNS)
def test_logs_are_full_1000_step_episodes(logs, name):
    rewards, speeds = logs[name]
    assert rewards.shape == speeds.shape == (1000,)
    assert np.all(np.isfinite(rewards)) and np.all(np.isfinite(speeds))


@pytest.mark.parametrize("name", RUNS)
def test_logged_rewards_follow_reward_function(logs, name):
    """r = 0.1 * vx with no collision penalty anywhere in these episodes."""
    rewards, speeds = logs[name]
    np.testing.assert_allclose(rewards, 0.1 * speeds, atol=1e-9)
    assert rewards.min() > -10.0 + 1.0  # no -10 collision step


@pytest.mark.parametrize(
    "name, mean_reward, mean_speed",
    [("sac", 0.289, 2.891), ("ppo", 0.138, 1.376)],
)
def test_readme_table_means(logs, name, mean_reward, mean_speed):
    rewards, speeds = logs[name]
    assert rewards.mean() == pytest.approx(mean_reward, abs=5e-4)
    assert speeds.mean() == pytest.approx(mean_speed, abs=5e-4)


def test_sac_has_highest_mean_reward(logs):
    means = {name: logs[name][0].mean() for name in RUNS}
    assert max(means, key=means.get) == "sac"


def test_compare_all_summary(monkeypatch, capsys, request):
    monkeypatch.chdir(request.config.rootpath / "src")
    compare_all.main()
    out = capsys.readouterr().out
    sac_block = out.split("\nSAC\n")[1]
    assert "Avg Reward: 0.289" in sac_block
    assert "Avg Speed:  2.891" in sac_block
