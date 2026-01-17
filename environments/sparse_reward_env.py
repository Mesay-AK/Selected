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


class ShapedRewardWrapper(gym.Wrapper):
    """
    Reward shaping wrapper that provides intermediate feedback while maintaining
    sparse-reward characteristics. Provides small rewards for progress toward goal.
    
    This is useful for environments where truly sparse rewards make learning too difficult,
    but we still want to test algorithms on challenging reward structures.
    """
    
    def __init__(self, env, success_reward=100.0, shaping_strength=0.1, use_threshold=False, threshold=195.0):
        super().__init__(env)
        self.success_reward = success_reward
        self.shaping_strength = shaping_strength  # How much shaping to apply (0.0 = no shaping, 1.0 = full original)
        self.use_threshold = use_threshold
        self.threshold = threshold
        self.episode_return = 0.0
        self.episode_length = 0
        self.best_position = -np.inf  # Track best position reached (for MountainCar)
        
    def reset(self, **kwargs):
        """Reset environment and episode tracking."""
        obs, info = self.env.reset(**kwargs)
        self.episode_return = 0.0
        self.episode_length = 0
        self.best_position = obs[0] if len(obs) >= 1 else -np.inf
        return obs, info
    
    def step(self, action):
        """Take step and return shaped reward."""
        obs, reward, terminated, truncated, info = self.env.step(action)
        
        self.episode_return += reward
        self.episode_length += 1
        done = terminated or truncated
        
        # Determine shaped reward
        shaped_reward = 0.0
        
        # For MountainCar: reward progress toward goal
        if hasattr(self.env, 'unwrapped') and 'MountainCar' in str(type(self.env.unwrapped)):
            # MountainCar: position is obs[0], goal is at 0.5
            current_position = obs[0]
            
            # Small reward for reaching new highest position
            if current_position > self.best_position:
                progress = current_position - self.best_position
                shaped_reward = self.shaping_strength * progress * 10  # Scale progress
                self.best_position = current_position
            else:
                # Very small reward for maintaining position (prevents pure exploration penalty)
                shaped_reward = self.shaping_strength * 0.01
        
        # For CartPole: small reward for each step (maintains balance)
        elif hasattr(self.env, 'unwrapped') and 'CartPole' in str(type(self.env.unwrapped)):
            # Small reward for each step (maintaining balance)
            shaped_reward = self.shaping_strength * 0.1
        
        # Terminal reward (much larger)
        if done:
            if self.use_threshold:
                success = self.episode_return >= self.threshold
            else:
                success = terminated and not truncated
            
            if success:
                shaped_reward += self.success_reward
            # No penalty for failure (sparse reward philosophy)
        
        return obs, shaped_reward, terminated, truncated, info


def make_shaped_mountain_car(render_mode=None, shaping_strength=0.1):
    """
    Create a reward-shaped MountainCar environment.
    
    Reward structure:
    - Small reward for progress (reaching higher positions)
    - Large reward (100) upon reaching the goal
    - Still sparse but with helpful guidance
    
    Args:
        shaping_strength: How much shaping to apply (0.0 = fully sparse, 1.0 = more guidance)
    """
    env = gym.make('MountainCar-v0', render_mode=render_mode)
    return ShapedRewardWrapper(env, success_reward=100.0, shaping_strength=shaping_strength, use_threshold=False)


def make_shaped_cartpole(render_mode=None, shaping_strength=0.1):
    """
    Create a reward-shaped CartPole environment.
    
    Reward structure:
    - Small reward for each step (maintaining balance)
    - Large reward (100) if episode lasts 200+ steps
    
    Args:
        shaping_strength: How much shaping to apply (0.0 = fully sparse, 1.0 = more guidance)
    """
    env = gym.make('CartPole-v1', render_mode=render_mode)
    return ShapedRewardWrapper(env, success_reward=100.0, shaping_strength=shaping_strength, use_threshold=True, threshold=195.0)