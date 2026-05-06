from f110_wrapper import F110GymWrapper
import numpy as np


def reactive_policy(state, lidar_dim=108):
    scan = state[:lidar_dim]

    left_mean = np.mean(scan[: lidar_dim // 3])
    front_mean = np.mean(scan[lidar_dim // 3 : 2 * lidar_dim // 3])
    right_mean = np.mean(scan[2 * lidar_dim // 3 :])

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

    for step in range(200):
        action = reactive_policy(state)
        state, reward, done, extra = env.step(action)

        collision = extra["collision"]
        speed = extra["speed"]

        print(
            f"step={step}, steer={action[0]:.2f}, speed_cmd={action[1]:.2f}, "
            f"actual_speed={speed:.2f}, reward={reward:.2f}, "
            f"collision={collision}, done={done}"
        )

        if done:
            print("Episode ended, resetting...")
            state, extra = env.reset()

    env.close()


if __name__ == "__main__":
    main()