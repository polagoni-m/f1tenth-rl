from f110_wrapper import F110GymWrapper
import numpy as np

env = F110GymWrapper(lidar_dim=108)

state = env.reset()
print("state shape:", state.shape)

for i in range(5):
    action = np.array([0.0, 1.0], dtype=np.float32)
    state, reward, done, info = env.step(action)
    print(f"step={i}, reward={reward}, done={done}, state_shape={state.shape}")

env.close()