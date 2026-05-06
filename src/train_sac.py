import os

from stable_baselines3 import SAC
from stable_baselines3.common.env_checker import check_env

from f110_sb3_env import F110SB3Env


def main():
    env = F110SB3Env()

    # optional check
    # if this causes issues, comment it out
    check_env(env, warn=True)

    model = SAC(
        policy="MlpPolicy",
        env=env,
        learning_rate=3e-4,
        buffer_size=100000,
        learning_starts=1000,
        batch_size=256,
        tau=0.005,
        gamma=0.99,
        train_freq=1,
        gradient_steps=1,
        verbose=1,
        tensorboard_log="../logs/sac_f110/",
    )

    model.learn(total_timesteps=50000)

    os.makedirs("../models", exist_ok=True)
    model.save("../models/sac_f110_model")

    env.close()
    print("SAC training complete and model saved.")


if __name__ == "__main__":
    main()