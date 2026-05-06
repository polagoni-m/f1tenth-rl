import os
import numpy as np
import matplotlib.pyplot as plt

from f110_wrapper import F110GymWrapper


def reactive_policy(state, lidar_dim=108):
    scan = state[:lidar_dim]

    left_mean = np.mean(scan[: lidar_dim // 3])
    front_mean = np.mean(scan[lidar_dim // 3: 2 * lidar_dim // 3])
    right_mean = np.mean(scan[2 * lidar_dim // 3:])

    steering = np.clip((right_mean - left_mean), -0.4, 0.4)

    if front_mean < 2.0:
        speed = 0.5
    elif front_mean < 5.0:
        speed = 1.0
    else:
        speed = 2.0

    return np.array([steering, speed], dtype=np.float32)


def main():
    env = F110GymWrapper(lidar_dim=108)
    state, extra = env.reset()

    xs = []
    ys = []
    rewards = []
    speeds = []
    steer_cmds = []
    speed_cmds = []
    collisions = []

    max_steps = 1000

    for step in range(max_steps):
        action = reactive_policy(state)
        state, reward, done, extra = env.step(action)

        raw_obs = extra["raw_obs"]

        x = float(raw_obs["poses_x"][0])
        y = float(raw_obs["poses_y"][0])
        speed = float(extra["speed"])
        collision = int(extra["collision"])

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

        if done:
            print("Episode ended -> reset")
            break

    env.close()

    os.makedirs("../plots", exist_ok=True)
    np.save("../plots/baseline_rewards.npy", rewards)
    np.save("../plots/baseline_speeds.npy", speeds)

    # 1. Trajectory plot
    plt.figure(figsize=(8, 6))
    plt.plot(xs, ys)
    plt.xlabel("x position")
    plt.ylabel("y position")
    plt.title("Reactive Baseline Trajectory")
    plt.grid(True)
    plt.savefig("../plots/baseline_trajectory.png", bbox_inches="tight")
    plt.close()

    # 2. Reward plot
    plt.figure(figsize=(8, 5))
    plt.plot(rewards)
    plt.xlabel("step")
    plt.ylabel("reward")
    plt.title("Reactive Baseline Reward per Step")
    plt.grid(True)
    plt.savefig("../plots/baseline_reward.png", bbox_inches="tight")
    plt.close()

    # 3. Speed plot
    plt.figure(figsize=(8, 5))
    plt.plot(speeds)
    plt.xlabel("step")
    plt.ylabel("actual speed")
    plt.title("Reactive Baseline Actual Speed per Step")
    plt.grid(True)
    plt.savefig("../plots/baseline_speed.png", bbox_inches="tight")
    plt.close()

    # 4. Steering plot
    plt.figure(figsize=(8, 5))
    plt.plot(steer_cmds)
    plt.xlabel("step")
    plt.ylabel("steering command")
    plt.title("Reactive Baseline Steering Command per Step")
    plt.grid(True)
    plt.savefig("../plots/baseline_steering.png", bbox_inches="tight")
    plt.close()

    print("\nSaved plots:")
    print("../plots/baseline_trajectory.png")
    print("../plots/baseline_reward.png")
    print("../plots/baseline_speed.png")
    print("../plots/baseline_steering.png")


if __name__ == "__main__":
    main()