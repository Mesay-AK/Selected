"""
Proximal Policy Optimization (PPO) Baseline

Implements PPO for sparse-reward RL as the state-of-the-art baseline.
Based on Schulman et al., "Proximal Policy Optimization Algorithms" (arXiv 2017).
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from typing import Tuple
from collections import deque
from tqdm import tqdm
from utils.neural_network import PolicyNetwork
from environments.sparse_reward_env import make_sparse_cartpole


class PPO:
    """
    Proximal Policy Optimization (PPO) for sparse-reward RL.
    
    Mathematical Definition:
    - Policy: π_θ(a|s) parameterized by θ
    - Value function: V^π(s) = E[Σₜ₌₀^∞ γᵗrₜ | s₀=s, π]
    - Advantage: A^π(s,a) = Q^π(s,a) - V^π(s)
    
    PPO Objective (Clipped):
    L(θ) = E[min(
        r(θ)·A^π_old(s,a),
        clip(r(θ), 1-ε, 1+ε)·A^π_old(s,a)
    )]
    
    where r(θ) = π_θ(a|s) / π_θ_old(a|s) is the importance sampling ratio.
    """
    
    def __init__(self,
                 env_factory,
                 state_dim: int,
                 action_dim: int,
                 continuous_action: bool = False,
                 lr: float = 3e-4,
                 gamma: float = 0.99,
                 eps_clip: float = 0.2,
                 value_coef: float = 0.5,
                 entropy_coef: float = 0.01,
                 max_grad_norm: float = 0.5,
                 hidden_dim: int = 64,
                 seed: int = None):
        """
        Initialize PPO agent.
        
        Args:
            env_factory: Function that creates environment instance
            state_dim: State space dimension
            action_dim: Action space dimension
            continuous_action: Whether action space is continuous
            lr: Learning rate
            gamma: Discount factor
            eps_clip: PPO clipping parameter
            value_coef: Value function loss coefficient
            entropy_coef: Entropy bonus coefficient
            max_grad_norm: Maximum gradient norm for clipping
            hidden_dim: Hidden layer dimension
            seed: Random seed
        """
        self.env_factory = env_factory
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.continuous_action = continuous_action
        self.lr = lr
        self.gamma = gamma
        self.eps_clip = eps_clip
        self.value_coef = value_coef
        self.entropy_coef = entropy_coef
        self.max_grad_norm = max_grad_norm
        
        # Policy and value networks
        self.policy_net = PolicyNetwork(
            state_dim, action_dim, continuous_action, hidden_dim
        )
        self.value_net = PolicyNetwork(
            state_dim, 1, continuous_action=False, hidden_dim=hidden_dim
        )
        
        self.optimizer = optim.Adam(
            list(self.policy_net.parameters()) + list(self.value_net.parameters()),
            lr=lr
        )
        
        self.seed = seed
        if seed is not None:
            torch.manual_seed(seed)
            np.random.seed(seed)
        
        self.fitness_history = []
        
    def select_action(self, state, deterministic=False):
        """Select action from policy."""
        with torch.no_grad():
            state_tensor = torch.FloatTensor(state)
            logits = self.policy_net(state_tensor)
            
            if self.continuous_action:
                action = logits.numpy()
                log_prob = torch.zeros(1)  # Simplified
            else:
                probs = torch.softmax(logits, dim=-1)
                if deterministic:
                    action = torch.argmax(probs).item()
                    log_prob = torch.log(probs[action] + 1e-8)
                else:
                    dist = torch.distributions.Categorical(probs)
                    action = dist.sample().item()
                    log_prob = dist.log_prob(torch.tensor(action))
            
            # Get value estimate
            value = self.value_net(state_tensor)
            
            return action, log_prob.item(), value.item()
    
    def compute_returns_advantages(self, rewards, values, dones):
        """Compute discounted returns and advantages using GAE."""
        returns = []
        advantages = []
        gae = 0
        
        next_value = 0
        for step in reversed(range(len(rewards))):
            if dones[step]:
                gae = 0
                next_value = 0
            
            delta = rewards[step] + self.gamma * next_value - values[step]
            gae = delta + self.gamma * 0.95 * gae  # GAE with lambda=0.95
            returns.insert(0, gae + values[step])
            advantages.insert(0, gae)
            next_value = values[step]
        
        return np.array(returns), np.array(advantages)
    
    def update(self, states, actions, old_log_probs, returns, advantages):
        """Update policy and value networks using PPO objective."""
        states = torch.FloatTensor(np.array(states))
        actions = torch.LongTensor(actions)
        old_log_probs = torch.FloatTensor(old_log_probs)
        returns = torch.FloatTensor(returns)
        advantages = torch.FloatTensor(advantages)
        
        # Normalize advantages
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        
        # Forward pass
        logits = self.policy_net(states)
        probs = torch.softmax(logits, dim=-1)
        dist = torch.distributions.Categorical(probs)
        
        new_log_probs = dist.log_prob(actions)
        entropy = dist.entropy().mean()
        
        # Policy loss (PPO clipped objective)
        ratio = torch.exp(new_log_probs - old_log_probs)
        surr1 = ratio * advantages
        surr2 = torch.clamp(ratio, 1 - self.eps_clip, 1 + self.eps_clip) * advantages
        policy_loss = -torch.min(surr1, surr2).mean()
        
        # Value loss
        values = self.value_net(states).squeeze()
        value_loss = nn.MSELoss()(values, returns)
        
        # Total loss
        loss = policy_loss + self.value_coef * value_loss - self.entropy_coef * entropy
        
        # Update
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            list(self.policy_net.parameters()) + list(self.value_net.parameters()),
            self.max_grad_norm
        )
        self.optimizer.step()
        
        return policy_loss.item(), value_loss.item(), entropy.item()
    
    def collect_trajectory(self, max_steps=500):
        """Collect a single trajectory."""
        env = self.env_factory()
        
        if self.seed is not None:
            obs, info = env.reset(seed=self.seed + np.random.randint(0, 1000))
        else:
            obs, info = env.reset()
        
        states, actions, rewards, old_log_probs, values, dones = [], [], [], [], [], []
        episode_return = 0
        
        for step in range(max_steps):
            action, log_prob, value = self.select_action(obs)
            
            states.append(obs)
            actions.append(action)
            old_log_probs.append(log_prob)
            values.append(value)
            
            obs, reward, terminated, truncated, info = env.step(action)
            rewards.append(reward)
            dones.append(terminated or truncated)
            episode_return += reward
            
            if terminated or truncated:
                break
        
        return states, actions, rewards, old_log_probs, values, dones, episode_return
    
    def run(self, max_iterations: int = 100, episodes_per_iter: int = 4, verbose: bool = True):
        """
        Run PPO training.
        
        Args:
            max_iterations: Maximum number of training iterations
            episodes_per_iter: Number of episodes per iteration
            verbose: Whether to show progress bar
            
        Returns:
            dict: Best fitness, fitness history, convergence info
        """
        best_fitness = -np.inf
        iterator = tqdm(range(max_iterations)) if verbose else range(max_iterations)
        
        for iteration in iterator:
            # Collect trajectories
            all_states, all_actions, all_rewards, all_log_probs, all_values, all_dones = [], [], [], [], [], []
            episode_returns = []
            
            for _ in range(episodes_per_iter):
                states, actions, rewards, log_probs, values, dones, ep_return = self.collect_trajectory()
                all_states.extend(states)
                all_actions.extend(actions)
                all_log_probs.extend(log_probs)
                all_values.extend(values)
                all_rewards.extend(rewards)
                all_dones.extend(dones)
                episode_returns.append(ep_return)
            
            # Compute returns and advantages
            returns, advantages = self.compute_returns_advantages(
                all_rewards, all_values, all_dones
            )
            
            # Update policy
            policy_loss, value_loss, entropy = self.update(
                all_states, all_actions, all_log_probs, returns, advantages
            )
            
            # Evaluate
            mean_return = np.mean(episode_returns)
            if mean_return > best_fitness:
                best_fitness = mean_return
            
            self.fitness_history.append({
                'mean': mean_return,
                'best': best_fitness,
                'policy_loss': policy_loss,
                'value_loss': value_loss,
                'entropy': entropy
            })
            
            if verbose:
                iterator.set_postfix({
                    'best': f'{best_fitness:.2f}',
                    'mean': f'{mean_return:.2f}'
                })
        
        return {
            'best_fitness': best_fitness,
            'fitness_history': self.fitness_history,
            'algorithm': 'Proximal Policy Optimization (PPO)'
        }