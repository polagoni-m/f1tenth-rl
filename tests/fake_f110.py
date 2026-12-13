"""A small stand-in for the F1TENTH Gym simulator, used only by the tests.

The real simulator (f1tenth/f1tenth_gym) pins old `gym`, `numba` and `pyglet`
versions and is not on PyPI, so CI cannot install it cheaply. This module
provides `gym.make("f110_gym:f110-v0", ...)` returning an environment with the
same reset/step signatures and observation dictionary keys as f110_gym, so the
repo's wrapper, Gymnasium env, baselines and trained policies can be exercised.

The physics is deliberately simple and is NOT the F1TENTH vehicle model:
a kinematic bicycle (wheelbase 0.33 m, dt 0.01 s) driving in a straight
corridor between two walls, with a 1080-beam, 270-degree (4.7 rad) LiDAR
ray-cast against the walls. Steering angle is positive to the left (CCW).
"""

import sys
import types

import numpy as np

NUM_BEAMS = 1080
FOV = 4.7  # rad, F1TENTH Gym default LiDAR field of view
MAX_RANGE = 30.0
WHEELBASE = 0.33
DT = 0.01
CAR_HALF_WIDTH = 0.15


class FakeF110Env:
    def __init__(self, num_agents=1, corridor_width=3.0, **kwargs):
        assert num_agents == 1
        self.corridor_width = corridor_width
        self.beam_angles = np.linspace(-FOV / 2, FOV / 2, NUM_BEAMS)
        self.actions = []
        self.reset_poses = []
        self.closed = False
        self.force_done = False
        self._set_pose(0.0, 0.0, 0.0)

    # ------------------------------------------------------------------ helpers
    def _set_pose(self, x, y, theta):
        self.x, self.y, self.theta = float(x), float(y), float(theta)
        self.v = 0.0
        self.yaw_rate = 0.0
        self.t = 0.0

    def _scan(self):
        half = self.corridor_width / 2
        phi = self.theta + self.beam_angles
        s = np.sin(phi)
        with np.errstate(divide="ignore", invalid="ignore"):
            d_up = np.where(s > 1e-9, (half - self.y) / s, np.inf)
            d_down = np.where(s < -1e-9, (-half - self.y) / s, np.inf)
        return np.clip(np.minimum(d_up, d_down), 0.0, MAX_RANGE)

    def _collided(self):
        return abs(self.y) > self.corridor_width / 2 - CAR_HALF_WIDTH

    def _obs(self):
        return {
            "ego_idx": 0,
            "scans": [self._scan()],
            "poses_x": [self.x],
            "poses_y": [self.y],
            "poses_theta": [self.theta],
            "linear_vels_x": [self.v],
            "linear_vels_y": [0.0],
            "ang_vels_z": [self.yaw_rate],
            "collisions": np.array([1.0 if self._collided() else 0.0]),
            "lap_times": np.array([self.t]),
            "lap_counts": np.array([0]),
        }

    # ------------------------------------------------------------------ gym API (old 4-tuple)
    def reset(self, poses):
        poses = np.asarray(poses)
        self.reset_poses.append(poses.copy())
        self._set_pose(*poses[0])
        return self._obs(), 0.0, False, {"checkpoint_done": False}

    def step(self, action):
        action = np.asarray(action)
        assert action.shape == (1, 2), action.shape
        self.actions.append(action.copy())
        steer, speed = float(action[0, 0]), float(action[0, 1])

        # first-order speed tracking with an acceleration limit
        self.v += float(np.clip(speed - self.v, -9.51 * DT, 9.51 * DT))
        self.yaw_rate = self.v / WHEELBASE * np.tan(steer)
        self.theta += self.yaw_rate * DT
        self.x += self.v * np.cos(self.theta) * DT
        self.y += self.v * np.sin(self.theta) * DT
        self.t += DT

        obs = self._obs()
        done = bool(obs["collisions"][0]) or self.force_done
        return obs, DT, done, {"checkpoint_done": False}

    def render(self, mode="human"):
        pass

    def close(self):
        self.closed = True


def make(env_id, **kwargs):
    assert env_id == "f110_gym:f110-v0", env_id
    kwargs.pop("disable_env_checker", None)
    env = FakeF110Env(**kwargs)
    make.last_env = env
    return env


make.last_env = None


def install():
    """Register fake `gym` and `f110_gym` modules in sys.modules."""
    gym = types.ModuleType("gym")
    gym.make = make
    gym.__fake__ = True
    sys.modules["gym"] = gym
    sys.modules["f110_gym"] = types.ModuleType("f110_gym")
