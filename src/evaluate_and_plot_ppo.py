import os
import numpy as np
import matplotlib.pyplot as plt
from stable_baselines3 import PPO
from f110_sb3_env import F110SB3Env


def main():
    env = F110SB3Env(render_mode=None)
    model = PPO.load("../models/ppo_f110_model")

    obs, info = env.reset()

    xs = []
    ys = []
    rewards = []
    speeds = []
    steer_cmds = []
    speed_cmds = []
    collisions = []

    max_steps = 1000

    for step in range(max_steps):
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)

        raw_obs = info["raw_obs"]

        x = float(raw_obs["poses_x"][0])
        y = float(raw_obs["poses_y"][0])
        speed = float(info["speed"])
        collision = int(info["collision"])

        xs.append(x)
        ys.append(y)
        rewards.append(float(reward))
        speeds.append(speed)
        steer_cmds.append(float(action[0]))
        speed_cmds.append(float(action[1]))
        collisions.append(collision)

        print(
            f"step={step}, x={x:.3f}, y={y:.3f}, "
            f"steer={action[0]:.3f}, speed_cmd={action[1]:.3f}, "
            f"reward={reward:.3f}, collision={collision}"
        )

        if terminated or truncated:
            print("Episode ended -> reset")
            break

    env.close()

    os.makedirs("../plots", exist_ok=True)
    np.save("../plots/ppo_rewards.npy", rewards)
    np.save("../plots/ppo_speeds.npy", speeds)

    # 1. Trajectory plot
    plt.figure(figsize=(8, 6))
    plt.plot(xs, ys)
    plt.xlabel("x position")
    plt.ylabel("y position")
    plt.title("PPO Agent Trajectory")
    plt.grid(True)
    plt.savefig("../plots/ppo_trajectory.png", bbox_inches="tight")
    plt.close()

    # 2. Reward plot
    plt.figure(figsize=(8, 5))
    plt.plot(rewards)
    plt.xlabel("step")
    plt.ylabel("reward")
    plt.title("PPO Reward per Step")
    plt.grid(True)
    plt.savefig("../plots/ppo_reward.png", bbox_inches="tight")
    plt.close()

    # 3. Speed plot
    plt.figure(figsize=(8, 5))
    plt.plot(speeds)
    plt.xlabel("step")
    plt.ylabel("actual speed")
    plt.title("PPO Actual Speed per Step")
    plt.grid(True)
    plt.savefig("../plots/ppo_speed.png", bbox_inches="tight")
    plt.close()

    # 4. Steering command plot
    plt.figure(figsize=(8, 5))
    plt.plot(steer_cmds)
    plt.xlabel("step")
    plt.ylabel("steering command")
    plt.title("PPO Steering Command per Step")
    plt.grid(True)
    plt.savefig("../plots/ppo_steering.png", bbox_inches="tight")
    plt.close()

    print("\nSaved plots:")
    print("../plots/ppo_trajectory.png")
    print("../plots/ppo_reward.png")
    print("../plots/ppo_speed.png")
    print("../plots/ppo_steering.png")


if __name__ == "__main__":
    main()