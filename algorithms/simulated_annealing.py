"""
Simulated Annealing for Neuroevolution

Implements Simulated Annealing (SA) with:
- Temperature schedule (exponential decay)
- Metropolis acceptance criterion
- Gaussian neighborhood operator
"""

import numpy as np
from typing import Callable, Tuple
from tqdm import tqdm


class SimulatedAnnealing:
    """
    Simulated Annealing for optimizing neural network weights.
    
    Mathematical Definition:
    - Current state: x(t) ∈ ℝᵈ (current weight vector)
    - Energy: E(x) = -fitness(x) (lower is better)
    - Neighborhood: Generate candidate x' = x + ε where ε ~ N(0, σ²)
    - Acceptance probability: P(accept) = min(1, exp(-(E(x') - E(x))/T))
    
    Temperature Schedule:
    T(t) = T₀ · αᵗ
    
    where:
    - T₀: Initial temperature
    - α: Cooling rate (typically 0.9 - 0.99)
    - t: Current iteration
    """
    
    def __init__(self,
                 dimension: int,
                 fitness_fn: Callable,
                 initial_temperature: float = 100.0,
                 cooling_rate: float = 0.95,
                 mutation_strength: float = 0.1,
                 bounds: Tuple[float, float] = (-1.0, 1.0)):
        """
        Initialize Simulated Annealing.
        
        Args:
            dimension: Dimension of weight vector
            fitness_fn: Function that takes weight_vector and returns fitness
            initial_temperature: Initial temperature T₀
            cooling_rate: Cooling rate α
            mutation_strength: Standard deviation of Gaussian neighborhood
            bounds: (min, max) bounds for initialization
        """
        self.dimension = dimension
        self.fitness_fn = fitness_fn
        self.initial_temperature = initial_temperature
        self.cooling_rate = cooling_rate
        self.mutation_strength = mutation_strength
        self.bounds = bounds
        
        # Initialize current state
        self.current_state = self._initialize_state()
        self.current_fitness = self.fitness_fn(self.current_state)
        
        # Track best
        self.best_state = self.current_state.copy()
        self.best_fitness = self.current_fitness
        
        self.fitness_history = []
        
    def _initialize_state(self):
        """Initialize random state within bounds."""
        return np.random.uniform(
            self.bounds[0],
            self.bounds[1],
            size=self.dimension
        )
    
    def _generate_neighbor(self, state):
        """Generate neighbor state using Gaussian perturbation."""
        neighbor = state + np.random.normal(0, self.mutation_strength, size=self.dimension)
        neighbor = np.clip(neighbor, self.bounds[0], self.bounds[1])
        return neighbor
    
    def _acceptance_probability(self, new_fitness, current_fitness, temperature):
        """
        Metropolis acceptance criterion.
        
        Since we're maximizing fitness, we use:
        P(accept) = min(1, exp((f_new - f_current) / T))
        """
        if new_fitness > current_fitness:
            return 1.0  # Always accept improvements
        
        # Calculate acceptance probability
        delta = new_fitness - current_fitness
        return np.exp(delta / temperature)
    
    def run(self, max_iterations: int = 1000, verbose: bool = True):
        """
        Run Simulated Annealing optimization.
        
        Args:
            max_iterations: Maximum number of iterations
            verbose: Whether to show progress bar
            
        Returns:
            dict: Best individual, fitness history, convergence info
        """
        temperature = self.initial_temperature
        iterator = tqdm(range(max_iterations)) if verbose else range(max_iterations)
        
        for iteration in iterator:
            # Generate neighbor
            neighbor_state = self._generate_neighbor(self.current_state)
            neighbor_fitness = self.fitness_fn(neighbor_state)
            
            # Metropolis acceptance
            accept_prob = self._acceptance_probability(
                neighbor_fitness,
                self.current_fitness,
                temperature
            )
            
            if np.random.rand() < accept_prob:
                self.current_state = neighbor_state
                self.current_fitness = neighbor_fitness
                
                # Update best if improved
                if neighbor_fitness > self.best_fitness:
                    self.best_state = neighbor_state.copy()
                    self.best_fitness = neighbor_fitness
            
            # Store fitness history
            self.fitness_history.append({
                'current': self.current_fitness,
                'best': self.best_fitness,
                'temperature': temperature
            })
            
            # Cool down
            temperature *= self.cooling_rate
            
            if verbose:
                iterator.set_postfix({
                    'best': f'{self.best_fitness:.2f}',
                    'current': f'{self.current_fitness:.2f}',
                    'T': f'{temperature:.2f}'
                })
        
        return {
            'best_individual': self.best_state,
            'best_fitness': self.best_fitness,
            'fitness_history': self.fitness_history,
            'algorithm': 'Simulated Annealing'
        }