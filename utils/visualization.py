"""
Visualization Utilities

Functions for plotting convergence curves and statistical analysis results.
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import List, Dict
import os


def plot_convergence_curves(results: Dict, save_path: str = None, show: bool = True):
    """
    Plot convergence curves (Fitness vs. Iterations) for all algorithms.
    
    Args:
        results: Dictionary mapping algorithm names to fitness history
        save_path: Path to save figure (optional)
        show: Whether to display figure
    """
    plt.figure(figsize=(12, 8))
    
    for algo_name, history in results.items():
        iterations = range(len(history))
        
        # Extract best fitness per iteration
        best_fitness = [h['best'] for h in history]
        mean_fitness = [h.get('mean', h['best']) for h in history]
        
        # Plot mean fitness with standard deviation if available
        plt.plot(iterations, mean_fitness, label=f'{algo_name} (mean)', linewidth=2)
        plt.plot(iterations, best_fitness, label=f'{algo_name} (best)', linestyle='--', alpha=0.7)
    
    plt.xlabel('Iteration', fontsize=12)
    plt.ylabel('Fitness', fontsize=12)
    plt.title('Convergence Curves: Fitness vs. Iterations', fontsize=14, fontweight='bold')
    plt.legend(fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else '.', exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    if show:
        plt.show()
    else:
        plt.close()


def plot_fitness_boxplot(final_fitness: Dict, save_path: str = None, show: bool = True):
    """
    Plot boxplot of final fitness scores across multiple runs.
    
    Args:
        final_fitness: Dictionary mapping algorithm names to list of final fitness scores
        save_path: Path to save figure (optional)
        show: Whether to display figure
    """
    plt.figure(figsize=(10, 6))
    
    data = []
    labels = []
    for algo_name, fitness_list in final_fitness.items():
        data.append(fitness_list)
        labels.append(algo_name)
    
    plt.boxplot(data, labels=labels)
    plt.ylabel('Final Fitness', fontsize=12)
    plt.title('Final Fitness Distribution Across Runs', fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else '.', exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    if show:
        plt.show()
    else:
        plt.close()


def print_statistical_summary(results: Dict):
    """
    Print statistical summary of results.
    
    Args:
        results: Dictionary mapping algorithm names to list of final fitness scores
    """
    print("\n" + "="*60)
    print("STATISTICAL SUMMARY")
    print("="*60)
    
    for algo_name, fitness_list in results.items():
        fitness_array = np.array(fitness_list)
        print(f"\n{algo_name}:")
        print(f"  Mean: {np.mean(fitness_array):.4f}")
        print(f"  Std:  {np.std(fitness_array):.4f}")
        print(f"  Min:  {np.min(fitness_array):.4f}")
        print(f"  Max:  {np.max(fitness_array):.4f}")
        print(f"  Median: {np.median(fitness_array):.4f}")
    
    print("="*60 + "\n")