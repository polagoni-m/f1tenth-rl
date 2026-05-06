import time
import numpy as np
from stable_baselines3 import PPO
from f110_sb3_env import F110SB3Env


def main():
    env = F110SB3Env(render_mode="human")
    model = PPO.load("../models/ppo_f110_model")

    obs, info = env.reset()

    for step in range(500):
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)

        print(
            f"step={step}, action={action}, reward={reward:.3f}, collision={info['collision']}"
        )

        # force render every step
        env.render()
        time.sleep(0.05)

        if terminated or truncated:
            print("Episode ended -> reset")
            obs, info = env.reset()

    env.close()


if __name__ == "__main__":
    main()