"""
Compare Sparse vs Shaped Rewards

This script demonstrates the difference between truly sparse rewards
and reward-shaped sparse rewards.
"""

import numpy as np
from environments.sparse_reward_env import (
    make_sparse_mountain_car, 
    make_shaped_mountain_car,
    make_sparse_cartpole,
    make_shaped_cartpole
)
from utils.neural_network import PolicyNetwork, WeightEncoder
from utils.fitness import FitnessEvaluator

def test_reward_structure(env_factory, name, n_episodes=10):
    """Test reward structure by running random policies."""
    print(f"\n{name}:")
    print("-" * 50)
    
    returns = []
    success_count = 0
    
    for episode in range(n_episodes):
        env = env_factory()
        obs, info = env.reset(seed=episode)
        episode_return = 0.0
        step_rewards = []
        
        for step in range(200):
            action = env.action_space.sample()
            obs, reward, terminated, truncated, info = env.step(action)
            episode_return += reward
            step_rewards.append(reward)
            if terminated or truncated:
                break
        
        returns.append(episode_return)
        if episode_return > 0:
            success_count += 1
        
        # Show reward distribution for first episode
        if episode == 0:
            non_zero_rewards = [r for r in step_rewards if r != 0]
            print(f"  Episode 1: Total return = {episode_return:.2f}")
            print(f"  Episode 1: Non-zero rewards = {len(non_zero_rewards)}/{len(step_rewards)}")
            if non_zero_rewards:
                print(f"  Episode 1: Reward values = {non_zero_rewards[:5]}...")
    
    print(f"\n  Success rate: {success_count}/{n_episodes} ({success_count/n_episodes*100:.1f}%)")
    print(f"  Mean return: {np.mean(returns):.2f} ± {np.std(returns):.2f}")
    print(f"  Min return: {np.min(returns):.2f}")
    print(f"  Max return: {np.max(returns):.2f}")

def test_with_network(env_factory, name, n_episodes=5):
    """Test with a random neural network."""
    print(f"\n{name} (with random network):")
    print("-" * 50)
    
    network = PolicyNetwork(input_dim=2 if 'MountainCar' in name else 4, 
                           output_dim=3 if 'MountainCar' in name else 2)
    encoder = WeightEncoder(network)
    
    # Random weights
    weight_vector = np.random.uniform(-1.0, 1.0, size=encoder.dimension)
    network = encoder.decode(weight_vector, network)
    
    evaluator = FitnessEvaluator(
        env_factory=env_factory,
        n_episodes=n_episodes,
        seed=42
    )
    
    fitness = evaluator.evaluate(network)
    print(f"  Fitness: {fitness:.2f}")

if __name__ == "__main__":
    print("="*60)
    print("REWARD STRUCTURE COMPARISON")
    print("="*60)
    
    # Test MountainCar
    print("\n" + "="*60)
    print("MOUNTAIN CAR")
    print("="*60)
    
    test_reward_structure(make_sparse_mountain_car, "Sparse Reward (no shaping)")
    test_reward_structure(lambda: make_shaped_mountain_car(shaping_strength=0.1), "Shaped Reward (shaping_strength=0.1)")
    test_reward_structure(lambda: make_shaped_mountain_car(shaping_strength=0.5), "Shaped Reward (shaping_strength=0.5)")
    
    test_with_network(make_sparse_mountain_car, "Sparse Reward")
    test_with_network(lambda: make_shaped_mountain_car(shaping_strength=0.1), "Shaped Reward (0.1)")
    
    # Test CartPole
    print("\n" + "="*60)
    print("CARTPOLE")
    print("="*60)
    
    test_reward_structure(make_sparse_cartpole, "Sparse Reward (no shaping)")
    test_reward_structure(lambda: make_shaped_cartpole(shaping_strength=0.1), "Shaped Reward (shaping_strength=0.1)")
    
    test_with_network(make_sparse_cartpole, "Sparse Reward")
    test_with_network(lambda: make_shaped_cartpole(shaping_strength=0.1), "Shaped Reward (0.1)")
    
    print("\n" + "="*60)
    print("CONCLUSION")
    print("="*60)
    print("""
    Reward shaping provides intermediate feedback that can significantly
    improve learning, especially for MountainCar where the original environment
    gives negative rewards for each step.
    
    Trade-offs:
    - Sparse rewards: More challenging, tests pure exploration
    - Shaped rewards: More learnable, still maintains sparse-reward characteristics
    
    For academic benchmarking, you might want to test both:
    1. Truly sparse (current implementation) - tests algorithm robustness
    2. Shaped sparse (new implementation) - more realistic, still challenging
    """)
