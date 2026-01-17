"""
Particle Swarm Optimization for Neuroevolution

Implements Particle Swarm Optimization (PSO) with:
- Velocity update with inertia weight
- Personal best and global best tracking
- Boundary handling
"""

import numpy as np
from typing import Callable, Tuple
from tqdm import tqdm


class ParticleSwarmOptimization:
    """
    Particle Swarm Optimization for optimizing neural network weights.
    
    Mathematical Definition:
    - Swarm: S = {x₁, x₂, ..., xₙ} where each xᵢ ∈ ℝᵈ is a particle
    - Velocity: vᵢ ∈ ℝᵈ represents particle velocity
    - Personal best: pᵢ = argmax{f(xᵢ(t))} for t ≤ current_iteration
    - Global best: g = argmax{f(xᵢ)} over all particles and iterations
    
    Velocity Update (Standard PSO):
    vᵢ(t+1) = w·vᵢ(t) + c₁·r₁·(pᵢ - xᵢ(t)) + c₂·r₂·(g - xᵢ(t))
    xᵢ(t+1) = xᵢ(t) + vᵢ(t+1)
    
    where:
    - w: inertia weight
    - c₁: cognitive coefficient
    - c₂: social coefficient
    - r₁, r₂: random vectors ~ U(0,1)
    """
    
    def __init__(self,
                 dimension: int,
                 fitness_fn: Callable,
                 swarm_size: int = 30,
                 w: float = 0.7,  # inertia weight
                 c1: float = 1.5,  # cognitive coefficient
                 c2: float = 1.5,  # social coefficient
                 v_max: float = 0.2,  # maximum velocity
                 bounds: Tuple[float, float] = (-1.0, 1.0)):
        """
        Initialize Particle Swarm Optimization.
        
        Args:
            dimension: Dimension of weight vector
            fitness_fn: Function that takes weight_vector and returns fitness
            swarm_size: Number of particles
            w: Inertia weight
            c1: Cognitive coefficient
            c2: Social coefficient
            v_max: Maximum velocity (relative to search space)
            bounds: (min, max) bounds for initialization
        """
        self.dimension = dimension
        self.fitness_fn = fitness_fn
        self.swarm_size = swarm_size
        self.w = w
        self.c1 = c1
        self.c2 = c2
        self.v_max = v_max
        self.bounds = bounds
        
        # Initialize swarm
        self.positions = self._initialize_swarm()
        self.velocities = np.zeros((swarm_size, dimension))
        
        # Personal and global bests
        self.personal_best_positions = self.positions.copy()
        self.personal_best_fitness = np.full(swarm_size, -np.inf)
        self.global_best_position = None
        self.global_best_fitness = -np.inf
        
        self.fitness_history = []
        
    def _initialize_swarm(self):
        """Initialize random swarm positions within bounds."""
        return np.random.uniform(
            self.bounds[0],
            self.bounds[1],
            size=(self.swarm_size, self.dimension)
        )
    
    def _evaluate_swarm(self):
        """Evaluate fitness for all particles."""
        fitness_scores = []
        for position in self.positions:
            fitness = self.fitness_fn(position)
            fitness_scores.append(fitness)
        return np.array(fitness_scores)
    
    def _update_velocity(self):
        """Update particle velocities according to PSO equations."""
        for i in range(self.swarm_size):
            # Random vectors
            r1 = np.random.rand(self.dimension)
            r2 = np.random.rand(self.dimension)
            
            # Velocity update
            inertia = self.w * self.velocities[i]
            cognitive = self.c1 * r1 * (self.personal_best_positions[i] - self.positions[i])
            social = self.c2 * r2 * (self.global_best_position - self.positions[i])
            
            self.velocities[i] = inertia + cognitive + social
            
            # Clip velocity to maximum
            v_max_abs = self.v_max * (self.bounds[1] - self.bounds[0])
            self.velocities[i] = np.clip(self.velocities[i], -v_max_abs, v_max_abs)
    
    def _update_positions(self):
        """Update particle positions."""
        self.positions = self.positions + self.velocities
        
        # Clip to bounds
        self.positions = np.clip(
            self.positions,
            self.bounds[0],
            self.bounds[1]
        )
    
    def run(self, max_iterations: int = 100, verbose: bool = True):
        """
        Run Particle Swarm Optimization.
        
        Args:
            max_iterations: Maximum number of iterations
            verbose: Whether to show progress bar
            
        Returns:
            dict: Best individual, fitness history, convergence info
        """
        # Initial evaluation
        fitness_scores = self._evaluate_swarm()
        self.personal_best_fitness = fitness_scores.copy()
        self.personal_best_positions = self.positions.copy()
        
        # Find global best
        best_idx = np.argmax(fitness_scores)
        self.global_best_position = self.positions[best_idx].copy()
        self.global_best_fitness = fitness_scores[best_idx]
        
        iterator = tqdm(range(max_iterations)) if verbose else range(max_iterations)
        
        for iteration in iterator:
            # Update velocities and positions
            self._update_velocity()
            self._update_positions()
            
            # Evaluate swarm
            fitness_scores = self._evaluate_swarm()
            
            # Update personal bests
            improved_mask = fitness_scores > self.personal_best_fitness
            self.personal_best_positions[improved_mask] = self.positions[improved_mask]
            self.personal_best_fitness[improved_mask] = fitness_scores[improved_mask]
            
            # Update global best
            best_idx = np.argmax(fitness_scores)
            if fitness_scores[best_idx] > self.global_best_fitness:
                self.global_best_position = self.positions[best_idx].copy()
                self.global_best_fitness = fitness_scores[best_idx]
            
            # Store fitness history
            self.fitness_history.append({
                'mean': np.mean(fitness_scores),
                'best': self.global_best_fitness,
                'std': np.std(fitness_scores)
            })
            
            if verbose:
                iterator.set_postfix({
                    'best': f'{self.global_best_fitness:.2f}',
                    'mean': f'{np.mean(fitness_scores):.2f}'
                })
        
        return {
            'best_individual': self.global_best_position,
            'best_fitness': self.global_best_fitness,
            'fitness_history': self.fitness_history,
            'algorithm': 'Particle Swarm Optimization'
        }