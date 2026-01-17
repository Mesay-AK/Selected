"""
Fixed Benchmark Script for Neuroevolution on Sparse-Reward RL

This version fixes several issues:
1. Adds sparse reward wrapper (as per project requirements)
2. Fixes DEAP creator cleanup issues
3. Adds proper statistical analysis
4. Ensures consistent evaluation across algorithms
5. Supports both discrete and continuous action spaces
"""

import numpy as np
import torch
import torch.nn as nn
import gymnasium as gym
from deap import base, creator, tools, algorithms
import matplotlib.pyplot as plt
from stable_baselines3 import PPO
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.env_util import make_vec_env
from scipy.stats import ranksums
import random
import os
import json
from typing import List, Dict

# Set seeds for reproducibility
SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)
random.seed(SEED)
os.environ['PYTHONHASHSEED'] = str(SEED)

# --- Module 1: Sparse Reward Wrapper ---
class SparseRewardWrapper(gym.Wrapper):
    """Wrapper that converts dense rewards to sparse rewards."""
    
    def __init__(self, env, success_reward=100.0, use_threshold=False, threshold=195.0):
        super().__init__(env)
        self.success_reward = success_reward
        self.use_threshold = use_threshold
        self.threshold = threshold
        self.episode_return = 0.0
        
    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.episode_return = 0.0
        return obs, info
    
    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        self.episode_return += reward
        done = terminated or truncated
        
        # Sparse reward: only reward at terminal state if successful
        sparse_reward = 0.0
        if done:
            if self.use_threshold:
                success = self.episode_return >= self.threshold
            else:
                success = terminated and not truncated
            
            if success:
                sparse_reward = self.success_reward
        
        return obs, sparse_reward, terminated, truncated, info


def make_sparse_cartpole():
    """Create sparse-reward CartPole environment."""
    env = gym.make('CartPole-v1')
    return SparseRewardWrapper(env, success_reward=100.0, use_threshold=True, threshold=195.0)


def make_sparse_mountain_car_continuous():
    """Create sparse-reward MountainCarContinuous environment."""
    env = gym.make('MountainCarContinuous-v0')
    return SparseRewardWrapper(env, success_reward=100.0, use_threshold=False)


# --- Module 2: Policy Network ---
class DiscretePolicy(nn.Module):
    """Policy network for discrete action spaces (e.g., CartPole)."""
    def __init__(self, state_dim, action_dim, hidden_dim=64):
        super(DiscretePolicy, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim)
        )
    
    def forward(self, state):
        return self.net(state)
    
    def sample_action(self, state):
        """Sample action from policy."""
        with torch.no_grad():
            state_tensor = torch.FloatTensor(state)
            logits = self.forward(state_tensor)
            probs = torch.softmax(logits, dim=-1)
            action = torch.multinomial(probs, 1).item()
        return action


class GaussianPolicy(nn.Module):
    """Policy network for continuous action spaces (e.g., MountainCarContinuous)."""
    def __init__(self, state_dim, action_dim, hidden_dim=32):
        super(GaussianPolicy, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU()
        )
        self.mean_head = nn.Linear(hidden_dim, action_dim)
        self.log_std_head = nn.Linear(hidden_dim, action_dim)
        # Action bounds for MountainCarContinuous: [-1, 1]
        self.action_bounds = (-1.0, 1.0)

    def forward(self, state):
        x = self.net(state)
        mean = self.mean_head(x)
        log_std = self.log_std_head(x)
        std = torch.exp(torch.clamp(log_std, -20, 2))  # Clamp for numerical stability
        return mean, std

    def sample_action(self, state):
        """Sample action from policy."""
        with torch.no_grad():
            state_tensor = torch.FloatTensor(state)
            mean, std = self.forward(state_tensor)
            action = torch.normal(mean, std)
            action = torch.clamp(action, self.action_bounds[0], self.action_bounds[1])
            return action.detach().numpy()


# Flatten/unflatten params for metaheuristics
def get_flat_params(model):
    """Get flattened parameters from model."""
    return np.concatenate([p.data.cpu().numpy().flatten() for p in model.parameters()])


def set_flat_params(model, flat_params):
    """Set model parameters from flattened array."""
    idx = 0
    for p in model.parameters():
        param_len = p.numel()
        p.data.copy_(torch.tensor(flat_params[idx:idx + param_len], dtype=torch.float32).view_as(p))
        idx += param_len


# --- Module 3: Fitness Evaluation ---
def evaluate_policy_custom(policy, env, episodes=10, max_steps=500, seed=None):
    """
    Evaluate policy on environment.
    
    For sparse rewards, we use undiscounted returns (or very high gamma).
    The sparse reward structure means discounting is less critical.
    """
    total_rewards = []
    for episode in range(episodes):
        if seed is not None:
            state, _ = env.reset(seed=seed + episode)
        else:
            state, _ = env.reset()
        
        done = False
        episode_reward = 0.0
        step = 0
        
        while not done and step < max_steps:
            action = policy.sample_action(state)
            state, reward, done, truncated, _ = env.step(action)
            episode_reward += reward  # Undiscounted for sparse rewards
            step += 1
            if truncated:
                done = True
        
        total_rewards.append(episode_reward)
    
    return np.mean(total_rewards)


# DEAP wrapper for fitness
def deap_fitness(individual, policy, env, seed=None):
    """Fitness function for DEAP."""
    set_flat_params(policy, np.array(individual))
    fitness = evaluate_policy_custom(policy, env, episodes=3, seed=seed)  # Reduced for speed
    return (fitness,)


# --- Module 4: Cleanup DEAP creators ---
def cleanup_deap_creators():
    """Remove existing DEAP creator classes to avoid conflicts."""
    if hasattr(creator, "FitnessMax"):
        del creator.FitnessMax
    if hasattr(creator, "Individual"):
        del creator.Individual


# --- Module 5: Optimizers ---
def run_de(env, policy, param_size, generations=30, pop_size=20, seed=None):
    """Run Differential Evolution using DEAP."""
    cleanup_deap_creators()
    
    creator.create("FitnessMax", base.Fitness, weights=(1.0,))
    creator.create("Individual", list, fitness=creator.FitnessMax)

    toolbox = base.Toolbox()
    toolbox.register("attr_float", random.uniform, -1, 1)
    toolbox.register("individual", tools.initRepeat, creator.Individual, 
                     toolbox.attr_float, n=param_size)
    toolbox.register("population", tools.initRepeat, list, toolbox.individual)
    toolbox.register("evaluate", deap_fitness, policy=policy, env=env, seed=seed)
    toolbox.register("mate", tools.cxTwoPoint)
    toolbox.register("mutate", tools.mutGaussian, mu=0, sigma=0.2, indpb=0.1)
    toolbox.register("select", tools.selTournament, tournsize=3)

    pop = toolbox.population(n=pop_size)
    
    # Evaluate initial population
    fitnesses = list(map(toolbox.evaluate, pop))
    for ind, fit in zip(pop, fitnesses):
        ind.fitness.values = fit
    
    stats = tools.Statistics(key=lambda ind: ind.fitness.values[0])
    stats.register("max", np.max)
    stats.register("mean", np.mean)

    logbook = tools.Logbook()
    convergence = []
    
    for gen in range(generations):
        offspring = algorithms.varAnd(pop, toolbox, cxpb=0.5, mutpb=0.2)
        fits = toolbox.map(toolbox.evaluate, offspring)
        for fit, ind in zip(fits, offspring):
            ind.fitness.values = fit
        pop = toolbox.select(offspring, len(pop))
        
        record = stats.compile(pop)
        logbook.record(gen=gen, **record)
        convergence.append(record['max'])
        print(f"DE Gen {gen}: Max Fitness {record['max']:.2f}, Mean {record['mean']:.2f}")

    return convergence


def run_pso(env, policy, param_size, generations=30, swarm_size=20, seed=None):
    """Run Particle Swarm Optimization."""
    if seed is not None:
        np.random.seed(seed)
    
    bounds = [-1, 1]
    positions = np.random.uniform(bounds[0], bounds[1], (swarm_size, param_size))
    velocities = np.random.uniform(-0.1, 0.1, (swarm_size, param_size))
    
    # Evaluate initial swarm
    personal_best_pos = positions.copy()
    personal_best_scores = np.array([deap_fitness(pos, policy, env, seed=seed)[0] for pos in positions])
    global_best_pos = personal_best_pos[np.argmax(personal_best_scores)].copy()
    global_best_score = np.max(personal_best_scores)

    w, c1, c2 = 0.8, 1.5, 1.5
    convergence = [global_best_score]

    for gen in range(1, generations):
        r1 = np.random.rand(swarm_size, param_size)
        r2 = np.random.rand(swarm_size, param_size)
        velocities = w * velocities + c1 * r1 * (personal_best_pos - positions) + c2 * r2 * (global_best_pos - positions)
        velocities = np.clip(velocities, -0.2, 0.2)  # Clip velocities
        positions += velocities
        positions = np.clip(positions, bounds[0], bounds[1])

        scores = np.array([deap_fitness(pos, policy, env, seed=seed)[0] for pos in positions])
        improved = scores > personal_best_scores
        personal_best_pos[improved] = positions[improved]
        personal_best_scores[improved] = scores[improved]

        if np.max(scores) > global_best_score:
            global_best_score = np.max(scores)
            global_best_pos = positions[np.argmax(scores)].copy()

        convergence.append(global_best_score)
        print(f"PSO Gen {gen}: Max Fitness {global_best_score:.2f}")

    return convergence


def run_sa(env, policy, param_size, generations=30, seed=None):
    """Run Simulated Annealing."""
    if seed is not None:
        np.random.seed(seed)
    
    current_params = np.random.uniform(-1, 1, param_size)
    current_score = deap_fitness(current_params, policy, env, seed=seed)[0]
    best_params = current_params.copy()
    best_score = current_score

    T = 1.0
    T_min = 0.01
    alpha = 0.95
    convergence = [best_score]

    for gen in range(1, generations):
        T = max(T * alpha, T_min)
        neighbor = current_params + np.random.normal(0, 0.1, param_size)
        neighbor = np.clip(neighbor, -1, 1)
        neighbor_score = deap_fitness(neighbor, policy, env, seed=seed)[0]

        delta = neighbor_score - current_score
        if delta > 0 or np.random.rand() < np.exp(delta / T):
            current_params = neighbor
            current_score = neighbor_score

        if current_score > best_score:
            best_score = current_score
            best_params = current_params.copy()

        convergence.append(best_score)
        print(f"SA Gen {gen}: Best Fitness {best_score:.2f}")

    return convergence


def run_ppo(env, timesteps=20000, eval_episodes=10, seed=None):
    """Run PPO baseline using stable-baselines3."""
    # Create vectorized environment
    vec_env = make_vec_env(lambda: env, n_envs=1, seed=seed)
    
    model = PPO(
        "MlpPolicy", 
        vec_env, 
        verbose=0, 
        seed=seed, 
        learning_rate=3e-4, 
        n_steps=512, 
        batch_size=32,
        gamma=0.99
    )
    
    convergence = []
    eval_freq = max(1000, timesteps // 30)  # Evaluate ~30 times
    
    for i in range(0, timesteps, eval_freq):
        model.learn(total_timesteps=eval_freq, reset_num_timesteps=False)
        mean_reward, _ = evaluate_policy(model, env, n_eval_episodes=eval_episodes)
        convergence.append(mean_reward)
        print(f"PPO Step {i+eval_freq}: Mean Reward {mean_reward:.2f}")
    
    return convergence


# --- Module 6: Statistical Analysis ---
def wilcoxon_rank_sum_test(results: Dict[str, List[float]], alpha=0.05):
    """Perform Wilcoxon rank-sum test for statistical significance."""
    print("\n" + "="*60)
    print("WILCOXON RANK-SUM TEST (Statistical Significance)")
    print("="*60)
    
    algo_names = list(results.keys())
    test_results = {}
    
    for i in range(len(algo_names)):
        for j in range(i + 1, len(algo_names)):
            algo1, algo2 = algo_names[i], algo_names[j]
            scores1 = np.array(results[algo1])
            scores2 = np.array(results[algo2])
            
            statistic, p_value = ranksums(scores1, scores2, alternative='two-sided')
            
            test_results[f"{algo1}_vs_{algo2}"] = {
                'statistic': float(statistic),
                'p_value': float(p_value),
                'significant': p_value < alpha
            }
            
            significance = "***" if p_value < 0.001 else "**" if p_value < 0.01 else "*" if p_value < alpha else "ns"
            
            print(f"\n{algo1} vs {algo2}:")
            print(f"  Statistic: {statistic:.4f}")
            print(f"  p-value: {p_value:.6f} {significance}")
            print(f"  Significant (alpha={alpha}): {'Yes' if p_value < alpha else 'No'}")
    
    print("="*60 + "\n")
    return test_results


# --- Main: Run all and Plot ---
if __name__ == "__main__":
    # Configuration
    USE_CONTINUOUS = False  # Set to True for MountainCarContinuous, False for CartPole
    N_RUNS = 5  # Number of independent runs
    GENERATIONS = 30
    POP_SIZE = 20
    
    print("="*60)
    print("BENCHMARKING NATURE-INSPIRED METAHEURISTICS")
    print("Topic: Neuroevolution for Sparse-Reward RL")
    print("="*60)
    
    if USE_CONTINUOUS:
        print("Environment: Sparse-Reward MountainCarContinuous")
        env_factory = make_sparse_mountain_car_continuous
        state_dim = 2
        action_dim = 1
        PolicyClass = GaussianPolicy
    else:
        print("Environment: Sparse-Reward CartPole")
        env_factory = make_sparse_cartpole
        state_dim = 4
        action_dim = 2
        PolicyClass = DiscretePolicy
    
    # Storage for results
    all_convergence = {
        'DE': [],
        'PSO': [],
        'SA': [],
        'PPO': []
    }
    final_scores = {
        'DE': [],
        'PSO': [],
        'SA': [],
        'PPO': []
    }
    
    # Run multiple independent runs
    for run in range(N_RUNS):
        seed = SEED + run * 1000
        print(f"\n{'='*60}")
        print(f"Run {run + 1}/{N_RUNS} (seed={seed})")
        print(f"{'='*60}")
        
        env = env_factory()
        policy = PolicyClass(state_dim, action_dim)
        param_size = len(get_flat_params(policy))
        
        print(f"Policy parameter size: {param_size}")
        
        # Run algorithms
        print("\nRunning DE...")
        de_conv = run_de(env, policy, param_size, generations=GENERATIONS, pop_size=POP_SIZE, seed=seed)
        all_convergence['DE'].append(de_conv)
        final_scores['DE'].append(de_conv[-1])
        
        print("\nRunning PSO...")
        pso_conv = run_pso(env, policy, param_size, generations=GENERATIONS, swarm_size=POP_SIZE, seed=seed)
        all_convergence['PSO'].append(pso_conv)
        final_scores['PSO'].append(pso_conv[-1])
        
        print("\nRunning SA...")
        sa_conv = run_sa(env, policy, param_size, generations=GENERATIONS, seed=seed)
        all_convergence['SA'].append(sa_conv)
        final_scores['SA'].append(sa_conv[-1])
        
        print("\nRunning PPO...")
        ppo_conv = run_ppo(env, timesteps=20000, eval_episodes=10, seed=seed)
        all_convergence['PPO'].append(ppo_conv)
        final_scores['PPO'].append(ppo_conv[-1])
    
    # Compute average convergence
    avg_convergence = {}
    for algo in all_convergence.keys():
        max_len = max(len(conv) for conv in all_convergence[algo])
        padded = []
        for conv in all_convergence[algo]:
            if len(conv) < max_len:
                conv_extended = conv + [conv[-1]] * (max_len - len(conv))
            else:
                conv_extended = conv
            padded.append(conv_extended)
        
        avg_convergence[algo] = np.mean(padded, axis=0)
    
    # Statistical summary
    print("\n" + "="*60)
    print("STATISTICAL SUMMARY")
    print("="*60)
    for algo, scores in final_scores.items():
        scores_array = np.array(scores)
        print(f"\n{algo}:")
        print(f"  Mean: {np.mean(scores_array):.4f}")
        print(f"  Std:  {np.std(scores_array):.4f}")
        print(f"  Min:  {np.min(scores_array):.4f}")
        print(f"  Max:  {np.max(scores_array):.4f}")
        print(f"  Median: {np.median(scores_array):.4f}")
    
    # Wilcoxon test
    wilcoxon_results = wilcoxon_rank_sum_test(final_scores)
    
    # Plot convergence
    plt.figure(figsize=(12, 8))
    for algo, conv in avg_convergence.items():
        plt.plot(conv, label=algo, linewidth=2)
    
    plt.xlabel('Generations / Updates', fontsize=12)
    plt.ylabel('Average Reward (Fitness)', fontsize=12)
    plt.title('Convergence Curves: Neuroevolution vs PPO (Sparse Rewards)', fontsize=14, fontweight='bold')
    plt.legend(fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('convergence_sparse.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # Save results
    results_summary = {
        'configuration': {
            'environment': 'MountainCarContinuous' if USE_CONTINUOUS else 'CartPole',
            'n_runs': N_RUNS,
            'generations': GENERATIONS,
            'pop_size': POP_SIZE
        },
        'final_scores': {k: [float(x) for x in v] for k, v in final_scores.items()},
        'final_scores_mean': {k: float(np.mean(v)) for k, v in final_scores.items()},
        'wilcoxon_tests': wilcoxon_results
    }
    
    with open('results_sparse.json', 'w') as f:
        json.dump(results_summary, f, indent=2)
    
    print("\nResults saved to:")
    print("  - convergence_sparse.png")
    print("  - results_sparse.json")
    print("="*60)
