"""
Sparse-Reward Reinforcement Learning Environment

Implements a sparse-reward variant of a standard RL environment for
testing neuroevolution algorithms. The environment only provides rewards
at specific milestones or upon task completion.
"""

import gymnasium as gym
import numpy as np
from gymnasium import spaces


class SparseRewardWrapper(gym.Wrapper):
    """
    Wrapper that converts dense rewards to sparse rewards.
    
    Original reward structure is replaced with:
    - 0 for all steps except terminal state
    - +100 (or specified) only upon task completion/success
    
    This creates a more challenging learning scenario for neuroevolution.
    """
    
    def __init__(self, env, success_reward=100.0, use_threshold=False, threshold=195.0):
        super().__init__(env)
        self.success_reward = success_reward
        self.use_threshold = use_threshold
        self.threshold = threshold
        self.episode_return = 0.0
        self.episode_length = 0
        
    def reset(self, **kwargs):
        """Reset environment and episode tracking."""
        obs, info = self.env.reset(**kwargs)
        self.episode_return = 0.0
        self.episode_length = 0
        return obs, info
    
    def step(self, action):
        """Take step and return sparse reward."""
        obs, reward, terminated, truncated, info = self.env.step(action)
        
        self.episode_return += reward
        self.episode_length += 1
        done = terminated or truncated
        
        # Sparse reward: only reward at terminal state if successful
        sparse_reward = 0.0
        
        if done:
            # Check if episode was successful
            if self.use_threshold:
                # For environments with cumulative rewards (e.g., CartPole)
                success = self.episode_return >= self.threshold
            else:
                # For environments with binary success (e.g., MountainCar)
                success = terminated and not truncated
            
            if success:
                sparse_reward = self.success_reward
            else:
                sparse_reward = 0.0
        
        return obs, sparse_reward, terminated, truncated, info
    
    def get_episode_metrics(self):
        """Get metrics from last completed episode."""
        return {
            'return': self.episode_return,
            'length': self.episode_length
        }


def make_sparse_cartpole(render_mode=None):
    """
    Create a sparse-reward CartPole environment.
    
    Sparse reward structure:
    - Reward = 0 for all steps
    - Reward = 100 only if episode lasts 200+ steps (success)
    """
    env = gym.make('CartPole-v1', render_mode=render_mode)
    return SparseRewardWrapper(env, success_reward=100.0, use_threshold=True, threshold=195.0)


def make_sparse_mountain_car(render_mode=None):
    """
    Create a sparse-reward MountainCar environment.
    
    Sparse reward structure:
    - Reward = 0 for all steps
    - Reward = 100 only upon reaching the goal
    """
    env = gym.make('MountainCar-v0', render_mode=render_mode)
    return SparseRewardWrapper(env, success_reward=100.0, use_threshold=False)