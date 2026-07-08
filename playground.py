# example.py
import gymnasium as gym
import gym_pusht

env = gym.make("gym_pusht/PushT-v0", render_mode="human")
observation, info = env.reset()

for _ in range(1000):
    action = env.action_space.sample()
    observation, reward, terminated, truncated, info = env.step(action)

    # observation is [x_circle, y_circle, x_square, y_square, theta_square]
    image = env.render()

    #print state information
    print("Observation:", observation)

    if terminated or truncated:
        observation, info = env.reset()
    
    # pause until the user presses a key
    input("Press Enter to continue...")
    
    

env.close()