import numpy as np

def summarize(name, rewards, speeds):
    print(f"\n{name}")
    print("-" * 30)
    print(f"Avg Reward: {np.mean(rewards):.3f}")
    print(f"Max Reward: {np.max(rewards):.3f}")
    print(f"Avg Speed:  {np.mean(speeds):.3f}")
    print(f"Max Speed:  {np.max(speeds):.3f}")


def main():
    # load all
    reactive_rewards = np.load("../plots/baseline_rewards.npy")
    reactive_speeds = np.load("../plots/baseline_speeds.npy")

    ppo_rewards = np.load("../plots/ppo_rewards.npy")
    ppo_speeds = np.load("../plots/ppo_speeds.npy")

    sac_rewards = np.load("../plots/sac_rewards.npy")
    sac_speeds = np.load("../plots/sac_speeds.npy")

    pp_rewards = np.load("../plots/pure_pursuit_rewards.npy")
    pp_speeds = np.load("../plots/pure_pursuit_speeds.npy")

    summarize("Reactive", reactive_rewards, reactive_speeds)
    summarize("Pure Pursuit", pp_rewards, pp_speeds)
    summarize("PPO", ppo_rewards, ppo_speeds)
    summarize("SAC", sac_rewards, sac_speeds)


if __name__ == "__main__":
    main()