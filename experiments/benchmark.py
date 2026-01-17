"""
Main Benchmarking Script

Runs all algorithms (GA, PSO, SA, PPO) on sparse-reward RL task
and generates convergence curves and statistical analysis.
"""

import numpy as np
import os
import sys
from scipy.stats import ranksums
from typing import Dict, List
import json

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from algorithms.genetic_algorithm import GeneticAlgorithm
from algorithms.particle_swarm import ParticleSwarmOptimization
from algorithms.simulated_annealing import SimulatedAnnealing
from algorithms.ppo_baseline import PPO
from utils.neural_network import PolicyNetwork, WeightEncoder
from utils.fitness import FitnessEvaluator
from environments.sparse_reward_env import make_sparse_mountain_car
from utils.visualization import plot_convergence_curves, plot_fitness_boxplot, print_statistical_summary


def wilcoxon_rank_sum_test(results: Dict, alpha: float = 0.05):
    """
    Perform Wilcoxon rank-sum test for statistical significance.
    
    Args:
        results: Dictionary mapping algorithm names to list of final fitness scores
        alpha: Significance level
        
    Returns:
        Dictionary with test results
    """
    algorithms = list(results.keys())
    n_algorithms = len(algorithms)
    
    print("\n" + "="*60)
    print("WILCOXON RANK-SUM TEST (Statistical Significance)")
    print("="*60)
    
    test_results = {}
    
    for i in range(n_algorithms):
        for j in range(i + 1, n_algorithms):
            algo1, algo2 = algorithms[i], algorithms[j]
            scores1 = np.array(results[algo1])
            scores2 = np.array(results[algo2])
            
            # Perform Wilcoxon rank-sum test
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


def run_single_experiment(algorithm_name: str, seed: int, config: Dict):
    """
    Run a single experiment with specified algorithm and seed.
    
    Args:
        algorithm_name: Name of algorithm to run
        seed: Random seed
        config: Configuration dictionary
        
    Returns:
        Result dictionary with fitness history and best fitness
    """
    np.random.seed(seed)
    
    # Create environment and network
    env_factory = config['env_factory']
    input_dim = config['input_dim']
    output_dim = config['output_dim']
    
    # Create network and encoder
    network = PolicyNetwork(input_dim, output_dim, continuous_action=False)
    encoder = WeightEncoder(network)
    dimension = encoder.dimension
    
    # Create fitness evaluator
    # MountainCar has max 200 steps, CartPole has 500
    max_steps = 200 if config['input_dim'] == 2 else 500
    fitness_evaluator = FitnessEvaluator(
        env_factory=env_factory,
        n_episodes=config['n_eval_episodes'],
        max_episode_steps=max_steps,
        seed=seed
    )
    
    # Fitness function wrapper
    def fitness_fn(weight_vector):
        return fitness_evaluator.evaluate_vector(weight_vector, encoder)
    
    # Run algorithm
    if algorithm_name == 'Genetic Algorithm':
        algo = GeneticAlgorithm(
            dimension=dimension,
            fitness_fn=fitness_fn,
            pop_size=config['ga_pop_size'],
            mutation_rate=config['ga_mutation_rate'],
            mutation_strength=config['ga_mutation_strength'],
            crossover_rate=config['ga_crossover_rate'],
            elitism=config['ga_elitism'],
            bounds=config['bounds']
        )
        result = algo.run(
            max_iterations=config['max_iterations'],
            verbose=False
        )
        
    elif algorithm_name == 'Particle Swarm Optimization':
        algo = ParticleSwarmOptimization(
            dimension=dimension,
            fitness_fn=fitness_fn,
            swarm_size=config['pso_swarm_size'],
            w=config['pso_w'],
            c1=config['pso_c1'],
            c2=config['pso_c2'],
            v_max=config['pso_v_max'],
            bounds=config['bounds']
        )
        result = algo.run(
            max_iterations=config['max_iterations'],
            verbose=False
        )
        
    elif algorithm_name == 'Simulated Annealing':
        algo = SimulatedAnnealing(
            dimension=dimension,
            fitness_fn=fitness_fn,
            initial_temperature=config['sa_initial_temp'],
            cooling_rate=config['sa_cooling_rate'],
            mutation_strength=config['sa_mutation_strength'],
            bounds=config['bounds']
        )
        result = algo.run(
            max_iterations=config['max_iterations'] * 10,  # SA needs more iterations
            verbose=False
        )
        
    elif algorithm_name == 'PPO':
        ppo = PPO(
            env_factory=env_factory,
            state_dim=input_dim,
            action_dim=output_dim,
            continuous_action=False,
            lr=config['ppo_lr'],
            gamma=config['ppo_gamma'],
            eps_clip=config['ppo_eps_clip'],
            seed=seed
        )
        result = ppo.run(
            max_iterations=config['max_iterations'],
            episodes_per_iter=config['ppo_episodes_per_iter'],
            verbose=False
        )
        
    else:
        raise ValueError(f"Unknown algorithm: {algorithm_name}")
    
    return result


def main():
    """Main benchmarking function."""
    
    # Configuration
    config = {
        'env_factory': make_sparse_mountain_car,
        'input_dim': 2,  # MountainCar observation space (position, velocity)
        'output_dim': 3,  # MountainCar action space (push left, no push, push right)
        'n_eval_episodes': 5,  # Increased for better signal
        'max_iterations': 100,  # Increased for harder problem
        'n_runs': 10,  # Number of independent runs
        'bounds': (-2.0, 2.0),  # Wider bounds for more exploration
        'seed_base': 42,
        
        # GA hyperparameters
        'ga_pop_size': 50,  # Larger population for harder problem
        'ga_mutation_rate': 0.15,  # Slightly higher mutation
        'ga_mutation_strength': 0.15,  # Slightly stronger mutation
        'ga_crossover_rate': 0.7,
        'ga_elitism': 2,
        
        # PSO hyperparameters
        'pso_swarm_size': 30,  # Larger swarm
        'pso_w': 0.7,
        'pso_c1': 1.5,
        'pso_c2': 1.5,
        'pso_v_max': 0.2,
        
        # SA hyperparameters
        'sa_initial_temp': 200.0,  # Higher initial temp for more exploration
        'sa_cooling_rate': 0.98,  # Slower cooling
        'sa_mutation_strength': 0.15,  # Stronger mutations
        
        # PPO hyperparameters
        'ppo_lr': 3e-4,
        'ppo_gamma': 0.99,
        'ppo_eps_clip': 0.2,
        'ppo_episodes_per_iter': 4,
    }
    
    algorithms = [
        'Genetic Algorithm',
        'Particle Swarm Optimization',
        'Simulated Annealing',
        'PPO'
    ]
    
    print("="*60)
    print("BENCHMARKING NATURE-INSPIRED METAHEURISTICS")
    print("Topic: Neuroevolution for Sparse-Reward RL")
    print("="*60)
    print(f"\nConfiguration:")
    print(f"  Environment: Sparse-Reward MountainCar")
    print(f"  Max iterations: {config['max_iterations']}")
    print(f"  Independent runs: {config['n_runs']}")
    print(f"  Algorithms: {', '.join(algorithms)}")
    print("="*60 + "\n")
    
    # Storage for results
    all_results = {algo: [] for algo in algorithms}
    all_fitness_histories = {algo: [] for algo in algorithms}
    final_fitness_scores = {algo: [] for algo in algorithms}
    
    # Run experiments
    for algo_name in algorithms:
        print(f"\nRunning {algo_name}...")
        print("-" * 40)
        
        for run in range(config['n_runs']):
            seed = config['seed_base'] + run * 1000
            print(f"  Run {run + 1}/{config['n_runs']} (seed={seed})...", end=' ', flush=True)
            
            try:
                result = run_single_experiment(algo_name, seed, config)
                all_fitness_histories[algo_name].append(result['fitness_history'])
                
                # Extract final fitness
                if 'best_fitness' in result:
                    final_fitness = result['best_fitness']
                elif 'best_individual' in result:
                    # Evaluate best individual one more time
                    final_fitness = result['best_fitness'] if 'best_fitness' in result else 0
                else:
                    final_fitness = result['fitness_history'][-1].get('best', 
                        result['fitness_history'][-1].get('mean', 0))
                
                final_fitness_scores[algo_name].append(final_fitness)
                print(f"[OK] (fitness={final_fitness:.2f})")
                
            except Exception as e:
                print(f"[ERROR] Error: {e}")
                final_fitness_scores[algo_name].append(0.0)
    
    # Compute average fitness histories
    avg_histories = {}
    for algo_name in algorithms:
        histories = all_fitness_histories[algo_name]
        if not histories:
            continue
        
        # Find maximum length
        max_len = max(len(h) for h in histories)
        
        # Pad histories and average
        padded_histories = []
        for h in histories:
            if len(h) < max_len:
                # Extend last values
                last = h[-1]
                h_extended = h + [last] * (max_len - len(h))
            else:
                h_extended = h
            padded_histories.append(h_extended)
        
        # Average across runs
        avg_history = []
        for i in range(max_len):
            best_values = [h[i]['best'] for h in padded_histories]
            mean_values = [h[i].get('mean', h[i]['best']) for h in padded_histories]
            avg_history.append({
                'best': np.mean(best_values),
                'mean': np.mean(mean_values),
                'std': np.std(mean_values)
            })
        
        avg_histories[algo_name] = avg_history
    
    # Print statistical summary
    print_statistical_summary(final_fitness_scores)
    
    # Perform Wilcoxon rank-sum test
    wilcoxon_results = wilcoxon_rank_sum_test(final_fitness_scores)
    
    # Create output directory
    os.makedirs('results', exist_ok=True)
    
    # Plot convergence curves
    print("\nGenerating convergence curves...")
    plot_convergence_curves(
        avg_histories,
        save_path='results/convergence_curves.png',
        show=False
    )
    
    # Plot boxplot
    print("Generating fitness distribution boxplot...")
    plot_fitness_boxplot(
        final_fitness_scores,
        save_path='results/fitness_boxplot.png',
        show=False
    )
    
    # Save results to JSON
    results_summary = {
        'configuration': config,
        'final_fitness': {k: float(np.mean(v)) for k, v in final_fitness_scores.items()},
        'final_fitness_all_runs': {k: [float(x) for x in v] for k, v in final_fitness_scores.items()},
        'wilcoxon_tests': wilcoxon_results
    }
    
    with open('results/results_summary.json', 'w') as f:
        json.dump(results_summary, f, indent=2)
    
    print("\n" + "="*60)
    print("BENCHMARKING COMPLETE")
    print("="*60)
    print("\nResults saved to:")
    print("  - results/convergence_curves.png")
    print("  - results/fitness_boxplot.png")
    print("  - results/results_summary.json")
    print("="*60 + "\n")


if __name__ == '__main__':
    main()