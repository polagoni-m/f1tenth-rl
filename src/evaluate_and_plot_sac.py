import os
import numpy as np
import matplotlib.pyplot as plt

from stable_baselines3 import SAC
from f110_sb3_env import F110SB3Env


def main():
    env = F110SB3Env()

    model = SAC.load("../models/sac_f110_model")

    obs, _ = env.reset()

    xs, ys = [], []
    rewards, speeds = [], []
    steer_cmds, speed_cmds = [], []
    collisions = []

    for step in range(1000):
        action, _ = model.predict(obs, deterministic=True)

        obs, reward, done, _, info = env.step(action)

        raw = info["raw_obs"]

        x = float(raw["poses_x"][0])
        y = float(raw["poses_y"][0])
        speed = float(info["speed"])
        collision = int(info["collision"])

        xs.append(x)
        ys.append(y)
        rewards.append(reward)
        speeds.append(speed)
        steer_cmds.append(action[0])
        speed_cmds.append(action[1])
        collisions.append(collision)

        print(f"step={step}, reward={reward:.3f}, collision={collision}")

        if done:
            break

    env.close()

    os.makedirs("../plots", exist_ok=True)

    np.save("../plots/sac_rewards.npy", rewards)
    np.save("../plots/sac_speeds.npy", speeds)

    # Trajectory
    plt.figure()
    plt.plot(xs, ys)
    plt.title("SAC Trajectory")
    plt.xlabel("x")
    plt.ylabel("y")
    plt.grid()
    plt.savefig("../plots/sac_trajectory.png")
    plt.close()

    # Reward
    plt.figure()
    plt.plot(rewards)
    plt.title("SAC Reward")
    plt.grid()
    plt.savefig("../plots/sac_reward.png")
    plt.close()

    # Speed
    plt.figure()
    plt.plot(speeds)
    plt.title("SAC Speed")
    plt.grid()
    plt.savefig("../plots/sac_speed.png")
    plt.close()

    # Steering
    plt.figure()
    plt.plot(steer_cmds)
    plt.title("SAC Steering")
    plt.grid()
    plt.savefig("../plots/sac_steering.png")
    plt.close()

    print("SAC plots saved!")


if __name__ == "__main__":
    main()