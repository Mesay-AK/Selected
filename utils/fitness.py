"""
Fitness Function for Neuroevolution

Defines how to evaluate a policy (neural network) on the sparse-reward
RL environment to compute fitness scores for metaheuristic algorithms.
"""

import numpy as np
import torch
from typing import Callable, Tuple
from environments.sparse_reward_env import make_sparse_cartpole


class FitnessEvaluator:
    """
    Evaluates fitness of a neural network policy on sparse-reward environment.
    
    Mathematical Definition:
    Fitness(θ) = (1/N) * Σᵢ₌₁ᴺ Rᵢ(θ)
    
    where:
    - θ: policy parameters (encoded weight vector)
    - N: number of evaluation episodes
    - Rᵢ(θ): return of episode i under policy π(θ)
    
    For sparse rewards, Rᵢ(θ) ∈ {0, r_success} where r_success is the
    sparse reward given only upon task completion.
    """
    
    def __init__(self, 
                 env_factory: Callable = make_sparse_cartpole,
                 n_episodes: int = 3,
                 max_episode_steps: int = 500,
                 seed: int = None):
        """
        Initialize fitness evaluator.
        
        Args:
            env_factory: Function that creates environment instance
            n_episodes: Number of episodes to average for fitness
            max_episode_steps: Maximum steps per episode
            seed: Random seed for reproducibility
        """
        self.env_factory = env_factory
        self.n_episodes = n_episodes
        self.max_episode_steps = max_episode_steps
        self.seed = seed
        
    def evaluate(self, network, env=None, deterministic=False):
        """
        Evaluate a policy network and return fitness score.
        
        Args:
            network: PolicyNetwork instance to evaluate
            env: Optional environment instance (if None, creates new one)
            deterministic: If True, use deterministic policy (argmax for discrete)
            
        Returns:
            float: Average return across n_episodes
        """
        if env is None:
            env = self.env_factory()
            
        returns = []
        
        for episode in range(self.n_episodes):
            if self.seed is not None:
                obs, info = env.reset(seed=self.seed + episode)
            else:
                obs, info = env.reset()
            
            episode_return = 0.0
            steps = 0
            
            for step in range(self.max_episode_steps):
                # Get action from policy
                with torch.no_grad():
                    if deterministic:
                        # Deterministic: use argmax for discrete actions
                        logits = network.forward(obs)
                        if network.continuous_action:
                            action = logits.numpy()
                        else:
                            action = torch.argmax(logits).item()
                    else:
                        # Stochastic: sample from policy
                        action = network.get_action(obs)
                
                # Take step in environment
                obs, reward, terminated, truncated, info = env.step(action)
                episode_return += reward
                steps += 1
                
                if terminated or truncated:
                    break
            
            returns.append(episode_return)
        
        # Average return across episodes
        fitness = np.mean(returns)
        return fitness
    
    def evaluate_vector(self, weight_vector, encoder, deterministic=False):
        """
        Evaluate a weight vector directly (without creating network).
        
        Args:
            weight_vector: numpy.ndarray, encoded weight vector
            encoder: WeightEncoder instance
            deterministic: Whether to use deterministic policy
            
        Returns:
            float: Fitness score
        """
        network = encoder.create_network_from_weights(weight_vector)
        return self.evaluate(network, deterministic=deterministic)


def fitness_function_factory(env_factory, n_episodes=3, seed=None):
    """
    Factory function to create fitness functions for metaheuristic algorithms.
    
    Returns a callable that takes a weight vector and returns fitness.
    """
    evaluator = FitnessEvaluator(env_factory=env_factory, n_episodes=n_episodes, seed=seed)
    
    def fitness_fn(weight_vector, encoder):
        """Fitness function compatible with metaheuristic algorithms."""
        return evaluator.evaluate_vector(weight_vector, encoder)
    
    return fitness_fn