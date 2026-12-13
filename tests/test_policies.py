"""The committed PPO and SAC checkpoints in models/: load, shapes, bounds and rollouts.

Runs on CPU. The policies are driven in the fake corridor from fake_f110.py,
so these tests check plumbing and determinism, not racing performance.
"""

import numpy as np
import pytest
import torch

sb3 = pytest.importorskip("stable_baselines3")

from f110_sb3_env import F110SB3Env  # noqa: E402

LOW = np.array([-0.4, 0.0], dtype=np.float32)
HIGH = np.array([0.4, 3.0], dtype=np.float32)


@pytest.fixture(scope="module")
def ppo(request):
    path = request.config.rootpath / "models" / "ppo_f110_model.zip"
    return sb3.PPO.load(path, device="cpu")


@pytest.fixture(scope="module")
def sac(request):
    path = request.config.rootpath / "models" / "sac_f110_model.zip"
    return sb3.SAC.load(path, device="cpu")


@pytest.fixture
def env():
    e = F110SB3Env()
    yield e
    e.close()


@pytest.mark.parametrize("name", ["ppo", "sac"])
def test_checkpoint_spaces_match_env(name, request, env):
    model = request.getfixturevalue(name)
    assert model.observation_space.shape == env.observation_space.shape == (111,)
    np.testing.assert_allclose(model.action_space.low, env.action_space.low)
    np.testing.assert_allclose(model.action_space.high, env.action_space.high)


def test_ppo_hyperparameters_match_readme(ppo):
    assert ppo.gamma == pytest.approx(0.99)
    assert ppo.batch_size == 64
    assert ppo.n_steps == 1024
    assert ppo.clip_range(1.0) == pytest.approx(0.2)
    assert ppo.learning_rate == pytest.approx(3e-4)
    # 20K requested; PPO finishes the last 1024-step rollout, so 20 * 1024 steps were run.
    assert ppo.num_timesteps == 20 * 1024


def test_sac_hyperparameters_match_readme(sac):
    assert sac.gamma == pytest.approx(0.99)
    assert sac.batch_size == 256
    assert sac.buffer_size == 100_000
    assert sac.tau == pytest.approx(0.005)
    assert sac.learning_rate == pytest.approx(3e-4)
    assert sac.num_timesteps == 50_000


def test_ppo_forward_pass_shapes(ppo):
    obs = torch.rand(5, 111) * 10
    with torch.no_grad():
        actions, values, log_prob = ppo.policy(obs)
    assert actions.shape == (5, 2)
    assert values.shape == (5, 1)
    assert log_prob.shape == (5,)
    first_layer = ppo.policy.mlp_extractor.policy_net[0]
    assert first_layer.in_features == 111


def test_sac_actor_and_twin_critic_shapes(sac):
    obs = torch.rand(4, 111) * 10
    with torch.no_grad():
        act = sac.policy.actor(obs, deterministic=True)
        q1, q2 = sac.policy.critic(obs, act)
    assert act.shape == (4, 2)
    # Actor output is tanh-squashed to [-1, 1] before rescaling to physical units.
    assert torch.all(act.abs() <= 1.0)
    assert q1.shape == q2.shape == (4, 1)


@pytest.mark.parametrize("name", ["ppo", "sac"])
def test_predict_is_deterministic_and_within_actuator_limits(name, request, env):
    model = request.getfixturevalue(name)
    obs, _ = env.reset()
    a1, _ = model.predict(obs, deterministic=True)
    a2, _ = model.predict(obs, deterministic=True)
    assert a1.shape == (2,)
    np.testing.assert_array_equal(a1, a2)
    assert np.all(a1 >= LOW - 1e-6) and np.all(a1 <= HIGH + 1e-6)

    batch = np.stack([obs] * 3)
    actions, _ = model.predict(batch, deterministic=True)
    assert actions.shape == (3, 2)


def rollout(model, steps=300):
    env = F110SB3Env()
    obs, _ = env.reset()
    trace = []
    for _ in range(steps):
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)
        trace.append((action.copy(), reward, info["speed"], info["collision"]))
        if terminated or truncated:
            break
    env.close()
    return trace


@pytest.mark.parametrize("name", ["ppo", "sac"])
def test_short_deterministic_rollout(name, request):
    model = request.getfixturevalue(name)
    trace_a = rollout(model)
    trace_b = rollout(model)

    assert len(trace_a) == len(trace_b) > 0
    for (act_a, r_a, *_), (act_b, r_b, *_) in zip(trace_a, trace_b):
        np.testing.assert_array_equal(act_a, act_b)
        assert r_a == r_b

    for action, reward, speed, collision in trace_a:
        assert np.all(np.isfinite(action))
        assert np.all(action >= LOW - 1e-6) and np.all(action <= HIGH + 1e-6)
        assert reward == pytest.approx(0.1 * speed - 10.0 * collision)
    # The policy actually drives forward.
    assert max(t[2] for t in trace_a) > 0.5
