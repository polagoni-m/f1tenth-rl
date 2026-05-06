import os
import numpy as np
import matplotlib.pyplot as plt

from f110_wrapper import F110GymWrapper


class SimplePurePursuit:
    def __init__(self, lookahead=0.8, target_speed=2.0):
        self.lookahead = lookahead
        self.target_speed = target_speed

    def act(self, extra):
        raw_obs = extra["raw_obs"]

        x = float(raw_obs["poses_x"][0])
        y = float(raw_obs["poses_y"][0])
        theta = float(raw_obs["poses_theta"][0])

        # Use lidar to estimate open direction ahead
        scan = raw_obs["scans"][0]
        n = len(scan)

        # focus on front 50% lidar sector
        start = n // 4
        end = 3 * n // 4
        front_scan = scan[start:end]

        best_idx_local = int(np.argmax(front_scan))
        best_idx = start + best_idx_local

        # convert lidar beam index to angle relative to car
        angle_min = -np.pi
        angle_max = np.pi
        beam_angle = angle_min + (angle_max - angle_min) * best_idx / (n - 1)

        # choose lookahead point in the direction of largest free space
        target_x = x + self.lookahead * np.cos(theta + beam_angle)
        target_y = y + self.lookahead * np.sin(theta + beam_angle)

        # pure-pursuit-like heading error
        alpha = np.arctan2(target_y - y, target_x - x) - theta
        alpha = np.arctan2(np.sin(alpha), np.cos(alpha))

        steering = np.clip(1.5 * alpha, -0.4, 0.4)

        front_mean = float(np.mean(front_scan))
        if front_mean < 2.0:
            speed = 0.8
        elif front_mean < 4.0:
            speed = 1.2
        else:
            speed = self.target_speed

        return np.array([steering, speed], dtype=np.float32)


def main():
    env = F110GymWrapper(lidar_dim=108)
    controller = SimplePurePursuit(lookahead=0.8, target_speed=2.0)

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
        action = controller.act(extra)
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

    np.save("../plots/pure_pursuit_rewards.npy", rewards)
    np.save("../plots/pure_pursuit_speeds.npy", speeds)

    # trajectory
    plt.figure(figsize=(8, 6))
    plt.plot(xs, ys)
    plt.xlabel("x position")
    plt.ylabel("y position")
    plt.title("Pure Pursuit Baseline Trajectory")
    plt.grid(True)
    plt.savefig("../plots/pure_pursuit_trajectory.png", bbox_inches="tight")
    plt.close()

    # reward
    plt.figure(figsize=(8, 5))
    plt.plot(rewards)
    plt.xlabel("step")
    plt.ylabel("reward")
    plt.title("Pure Pursuit Baseline Reward per Step")
    plt.grid(True)
    plt.savefig("../plots/pure_pursuit_reward.png", bbox_inches="tight")
    plt.close()

    # speed
    plt.figure(figsize=(8, 5))
    plt.plot(speeds)
    plt.xlabel("step")
    plt.ylabel("actual speed")
    plt.title("Pure Pursuit Baseline Actual Speed per Step")
    plt.grid(True)
    plt.savefig("../plots/pure_pursuit_speed.png", bbox_inches="tight")
    plt.close()

    # steering
    plt.figure(figsize=(8, 5))
    plt.plot(steer_cmds)
    plt.xlabel("step")
    plt.ylabel("steering command")
    plt.title("Pure Pursuit Baseline Steering Command per Step")
    plt.grid(True)
    plt.savefig("../plots/pure_pursuit_steering.png", bbox_inches="tight")
    plt.close()

    print("\nSaved plots:")
    print("../plots/pure_pursuit_trajectory.png")
    print("../plots/pure_pursuit_reward.png")
    print("../plots/pure_pursuit_speed.png")
    print("../plots/pure_pursuit_steering.png")


if __name__ == "__main__":
    main()