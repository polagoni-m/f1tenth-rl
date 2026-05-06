import gym
import f110_gym
import numpy as np


class F110GymWrapper:
    def __init__(self, lidar_dim=108):
        self.env = gym.make(
            "f110_gym:f110-v0",
            num_agents=1,
            disable_env_checker=True,
        )
        self.lidar_dim = lidar_dim
        self.reset_pose = np.array([[0.0, 0.0, 0.0]], dtype=np.float32)

    def _process_obs(self, obs_dict):
        scan = obs_dict["scans"][0]
        idx = np.linspace(0, len(scan) - 1, self.lidar_dim).astype(int)
        scan_ds = scan[idx]

        ego = np.array(
            [
                obs_dict["linear_vels_x"][0],
                obs_dict["linear_vels_y"][0],
                obs_dict["ang_vels_z"][0],
            ],
            dtype=np.float32,
        )

        state = np.concatenate([scan_ds, ego]).astype(np.float32)
        return state

    def reset(self):
        obs, _, done, info = self.env.reset(poses=self.reset_pose)
        state = self._process_obs(obs)

        extra = {
            "collision": int(obs["collisions"][0]),
            "lap_time": float(obs["lap_times"][0]),
            "lap_count": int(obs["lap_counts"][0]),
            "speed": float(obs["linear_vels_x"][0]),
            "raw_obs": obs,
            "env_info": info,
        }
        return state, extra

    def step(self, action):
        action = np.array(action, dtype=np.float32).reshape(1, 2)
        obs, _, done, info = self.env.step(action)

        speed = float(obs["linear_vels_x"][0])
        collision = int(obs["collisions"][0])

        reward = 0.1 * speed

        if collision == 1:
            reward -= 10.0
            done = True

        state = self._process_obs(obs)

        extra = {
            "collision": collision,
            "lap_time": float(obs["lap_times"][0]),
            "lap_count": int(obs["lap_counts"][0]),
            "speed": speed,
            "raw_obs": obs,
            "env_info": info,
        }

        return state, reward, done, extra

    def close(self):
        self.env.close()