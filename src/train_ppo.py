import os

from stable_baselines3 import PPO
from stable_baselines3.common.env_checker import check_env

from f110_sb3_env import F110SB3Env


def main():
    env = F110SB3Env()

    # Now this should work with gymnasium-style API
    check_env(env, warn=True)

    model = PPO(
        policy="MlpPolicy",
        env=env,
        learning_rate=3e-4,
        n_steps=1024,
        batch_size=64,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.01,
        vf_coef=0.5,
        max_grad_norm=0.5,
        verbose=1,
        tensorboard_log="../logs/ppo_f110/",
    )

    model.learn(total_timesteps=20000)

    os.makedirs("../models", exist_ok=True)
    model.save("../models/ppo_f110_model")

    env.close()
    print("PPO training complete and model saved.")


if __name__ == "__main__":
    main()