import gymnasium as gym

env = gym.make(
    "CarRacing-v3",
    render_mode="human",
    continuous=False
)

try:
    observation, info = env.reset(seed=42)

    print("Gymnasium version:", gym.__version__)
    print("Observation shape:", observation.shape)
    print("Action space:", env.action_space)

    for step in range(500):
        action = env.action_space.sample()
        observation, reward, terminated, truncated, info = env.step(action)

        if terminated or truncated:
            observation, info = env.reset(seed=42)

finally:
    env.close()

print("Simulation test completed.")
