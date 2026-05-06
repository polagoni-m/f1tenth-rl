from f110_sb3_env import F110SB3Env

env = F110SB3Env()

obs = env.reset()
print("obs shape:", obs.shape)

for i in range(5):
    action = env.action_space.sample()
    obs, reward, done, _ = env.step(action)
    print(f"step={i}, reward={reward}, done={done}")