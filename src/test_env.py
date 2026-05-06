import gym
import f110_gym
import numpy as np

env = gym.make(
    "f110_gym:f110-v0",
    num_agents=1,
    disable_env_checker=True,
)

poses = np.array([[0.0, 0.0, 0.0]], dtype=np.float32)

obs, reward, done, info = env.reset(poses=poses)
print("RESET WORKED")
print("obs type:", type(obs))

if isinstance(obs, dict):
    print("obs keys:", obs.keys())
    for k, v in obs.items():
        try:
            print(k, np.array(v).shape)
        except Exception:
            print(k, type(v))

for i in range(5):
    action = np.array([[0.0, 1.0]], dtype=np.float32)
    obs, reward, done, info = env.step(action)
    print(f"step={i}, reward={reward}, done={done}")

env.close()
print("ENV WORKING")