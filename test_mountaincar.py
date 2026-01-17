"""
Quick test to diagnose MountainCar issues
"""
import numpy as np
import torch
from environments.sparse_reward_env import make_sparse_mountain_car
from utils.neural_network import PolicyNetwork, WeightEncoder
from utils.fitness import FitnessEvaluator

# Test 1: Check if environment works
print("Test 1: Environment check")
env = make_sparse_mountain_car()
obs, info = env.reset()
print(f"Observation shape: {obs.shape}")
print(f"Observation range: [{obs.min():.3f}, {obs.max():.3f}]")
print(f"Action space: {env.action_space}")

# Test 2: Random policy
print("\nTest 2: Random policy (100 episodes)")
random_returns = []
for _ in range(100):
    env = make_sparse_mountain_car()
    obs, info = env.reset()
    total_reward = 0
    for _ in range(200):
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        if terminated or truncated:
            break
    random_returns.append(total_reward)
print(f"Random policy success rate: {np.mean([r > 0 for r in random_returns]) * 100:.1f}%")
print(f"Random policy mean return: {np.mean(random_returns):.2f}")

# Test 3: Network with default initialization
print("\nTest 3: Default initialized network (10 episodes)")
network = PolicyNetwork(2, 3, continuous_action=False)
encoder = WeightEncoder(network)
evaluator = FitnessEvaluator(
    env_factory=make_sparse_mountain_car,
    n_episodes=10,
    max_episode_steps=200
)
fitness = evaluator.evaluate(network)
print(f"Default network fitness: {fitness:.2f}")

# Test 4: Network with random weights in [-1, 1]
print("\nTest 4: Random weights in [-1, 1] (10 networks, 10 episodes each)")
fitnesses = []
for i in range(10):
    network = PolicyNetwork(2, 3, continuous_action=False)
    encoder = WeightEncoder(network)
    weight_vector = np.random.uniform(-1.0, 1.0, size=encoder.dimension)
    network = encoder.decode(weight_vector, network)
    fitness = evaluator.evaluate(network)
    fitnesses.append(fitness)
    print(f"  Network {i+1}: fitness = {fitness:.2f}")
print(f"Mean fitness: {np.mean(fitnesses):.2f} ± {np.std(fitnesses):.2f}")
print(f"Success rate: {np.mean([f > 0 for f in fitnesses]) * 100:.1f}%")

# Test 5: Check if we can reach the goal with a good policy
print("\nTest 5: Manual policy test (always push right)")
env = make_sparse_mountain_car()
obs, info = env.reset()
total_reward = 0
for step in range(200):
    action = 2  # Push right
    obs, reward, terminated, truncated, info = env.step(action)
    total_reward += reward
    if terminated or truncated:
        print(f"  Episode ended at step {step}, terminated={terminated}, truncated={truncated}")
        print(f"  Final reward: {reward}")
        print(f"  Total reward: {total_reward}")
        break
print(f"Final position: {obs[0]:.3f} (goal is at 0.5)")
