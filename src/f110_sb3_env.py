import gymnasium as gym
from gymnasium import spaces
import numpy as np

from f110_wrapper import F110GymWrapper


class F110SB3Env(gym.Env):
    metadata = {"render_modes": ["human"], "render_fps": 30}

    def __init__(self, render_mode=None):
        super().__init__()

        self.render_mode = render_mode
        self.env = F110GymWrapper(lidar_dim=108)

        # 108 lidar + 3 ego features
        self.observation_space = spaces.Box(
            low=0.0,
            high=100.0,
            shape=(111,),
            dtype=np.float32,
        )

        # action = [steering, speed]
        self.action_space = spaces.Box(
            low=np.array([-0.4, 0.0], dtype=np.float32),
            high=np.array([0.4, 3.0], dtype=np.float32),
            dtype=np.float32,
        )

        self.state = None

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        state, extra = self.env.reset()
        self.state = state
        info = extra

        if self.render_mode == "human":
            self.render()

        return state, info

    def step(self, action):
        state, reward, done, extra = self.env.step(action)
        self.state = state

        terminated = done
        truncated = False
        info = extra

        if self.render_mode == "human":
            self.render()

        return state, reward, terminated, truncated, info

    def render(self):
        try:
            base_env = self.env.env

            # try standard human render
            base_env.render(mode="human")

            # try to force window refresh if renderer exists
            if hasattr(base_env, "renderer") and base_env.renderer is not None:
                renderer = base_env.renderer
                if hasattr(renderer, "dispatch_events"):
                    renderer.dispatch_events()
                if hasattr(renderer, "on_draw"):
                    renderer.on_draw()
                if hasattr(renderer, "flip"):
                    renderer.flip()

        except TypeError:
            try:
                self.env.env.render()
            except Exception:
                pass
        except Exception:
            pass

    def close(self):
        self.env.close()