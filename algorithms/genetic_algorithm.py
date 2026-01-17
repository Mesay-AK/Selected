"""
Genetic Algorithm for Neuroevolution

Implements a standard Genetic Algorithm (GA) with:
- Selection (tournament or roulette wheel)
- Crossover (uniform or single-point)
- Mutation (Gaussian noise)
- Elitism
"""

import numpy as np
from typing import Callable, Tuple, List
from tqdm import tqdm


class GeneticAlgorithm:
    """
    Genetic Algorithm for optimizing neural network weights.
    
    Mathematical Definition:
    - Population: P(t) = {θ₁, θ₂, ..., θₙ} where each θᵢ ∈ ℝᵈ
    - Fitness: f(θᵢ) = FitnessEvaluator(π(θᵢ))
    - Selection: Select parents based on fitness
    - Crossover: Create offspring by combining parent parameters
    - Mutation: Add noise to offspring with probability p_mut
    - Elitism: Preserve best k individuals
    
    Pseudocode:
    1. Initialize population P(0)
    2. Evaluate fitness f(θᵢ) for all θᵢ ∈ P(t)
    3. Select parents for mating
    4. Create offspring via crossover
    5. Apply mutation to offspring
    6. Select survivors (elitism + offspring)
    7. t = t + 1, repeat until convergence
    """
    
    def __init__(self,
                 dimension: int,
                 fitness_fn: Callable,
                 pop_size: int = 50,
                 mutation_rate: float = 0.1,
                 mutation_strength: float = 0.1,
                 crossover_rate: float = 0.7,
                 elitism: int = 2,
                 selection_method: str = 'tournament',
                 tournament_size: int = 3,
                 bounds: Tuple[float, float] = (-1.0, 1.0)):
        """
        Initialize Genetic Algorithm.
        
        Args:
            dimension: Dimension of weight vector
            fitness_fn: Function that takes weight_vector and returns fitness
            pop_size: Population size
            mutation_rate: Probability of mutating each parameter
            mutation_strength: Standard deviation of Gaussian mutation
            crossover_rate: Probability of crossover
            elitism: Number of best individuals to preserve
            selection_method: 'tournament' or 'roulette'
            tournament_size: Size of tournament for selection
            bounds: (min, max) bounds for initialization
        """
        self.dimension = dimension
        self.fitness_fn = fitness_fn
        self.pop_size = pop_size
        self.mutation_rate = mutation_rate
        self.mutation_strength = mutation_strength
        self.crossover_rate = crossover_rate
        self.elitism = elitism
        self.selection_method = selection_method
        self.tournament_size = tournament_size
        self.bounds = bounds
        
        # Initialize population
        self.population = self._initialize_population()
        self.fitness_history = []
        
    def _initialize_population(self):
        """Initialize random population within bounds."""
        return np.random.uniform(
            self.bounds[0], 
            self.bounds[1], 
            size=(self.pop_size, self.dimension)
        )
    
    def _evaluate_population(self):
        """Evaluate fitness for all individuals in population."""
        fitness_scores = []
        for individual in self.population:
            fitness = self.fitness_fn(individual)
            fitness_scores.append(fitness)
        return np.array(fitness_scores)
    
    def _select_parents(self, fitness_scores, n_parents=2):
        """Select parents using tournament or roulette wheel selection."""
        parents = []
        
        if self.selection_method == 'tournament':
            for _ in range(n_parents):
                # Tournament selection
                tournament_indices = np.random.choice(
                    len(self.population), 
                    size=self.tournament_size, 
                    replace=False
                )
                tournament_fitness = fitness_scores[tournament_indices]
                winner_idx = tournament_indices[np.argmax(tournament_fitness)]
                parents.append(self.population[winner_idx].copy())
                
        elif self.selection_method == 'roulette':
            # Roulette wheel selection (fitness proportional)
            # Normalize fitness to probabilities (handle negative fitness)
            min_fitness = np.min(fitness_scores)
            normalized_fitness = fitness_scores - min_fitness + 1e-10
            probabilities = normalized_fitness / np.sum(normalized_fitness)
            
            for _ in range(n_parents):
                parent_idx = np.random.choice(len(self.population), p=probabilities)
                parents.append(self.population[parent_idx].copy())
        
        return parents
    
    def _crossover(self, parent1, parent2):
        """Uniform crossover between two parents."""
        if np.random.rand() > self.crossover_rate:
            # No crossover, return parents
            return parent1.copy(), parent2.copy()
        
        # Uniform crossover
        mask = np.random.rand(self.dimension) < 0.5
        offspring1 = np.where(mask, parent1, parent2)
        offspring2 = np.where(mask, parent2, parent1)
        
        return offspring1, offspring2
    
    def _mutate(self, individual):
        """Apply Gaussian mutation to individual."""
        mutated = individual.copy()
        mask = np.random.rand(self.dimension) < self.mutation_rate
        noise = np.random.normal(0, self.mutation_strength, size=self.dimension)
        mutated[mask] += noise[mask]
        
        # Clip to bounds
        mutated = np.clip(mutated, self.bounds[0], self.bounds[1])
        return mutated
    
    def run(self, max_iterations: int = 100, verbose: bool = True):
        """
        Run Genetic Algorithm optimization.
        
        Args:
            max_iterations: Maximum number of generations
            verbose: Whether to show progress bar
            
        Returns:
            dict: Best individual, fitness history, convergence info
        """
        iterator = tqdm(range(max_iterations)) if verbose else range(max_iterations)
        
        best_fitness = -np.inf
        best_individual = None
        
        for iteration in iterator:
            # Evaluate population
            fitness_scores = self._evaluate_population()
            
            # Track best
            max_idx = np.argmax(fitness_scores)
            if fitness_scores[max_idx] > best_fitness:
                best_fitness = fitness_scores[max_idx]
                best_individual = self.population[max_idx].copy()
            
            # Store fitness history
            self.fitness_history.append({
                'mean': np.mean(fitness_scores),
                'best': best_fitness,
                'std': np.std(fitness_scores)
            })
            
            if verbose:
                iterator.set_postfix({
                    'best': f'{best_fitness:.2f}',
                    'mean': f'{np.mean(fitness_scores):.2f}'
                })
            
            # Selection, crossover, mutation
            new_population = []
            
            # Elitism: preserve best individuals
            elite_indices = np.argsort(fitness_scores)[-self.elitism:]
            for idx in elite_indices:
                new_population.append(self.population[idx].copy())
            
            # Generate offspring
            while len(new_population) < self.pop_size:
                parents = self._select_parents(fitness_scores, n_parents=2)
                offspring1, offspring2 = self._crossover(parents[0], parents[1])
                offspring1 = self._mutate(offspring1)
                offspring2 = self._mutate(offspring2)
                
                new_population.extend([offspring1, offspring2])
            
            # Trim to population size
            self.population = np.array(new_population[:self.pop_size])
        
        return {
            'best_individual': best_individual,
            'best_fitness': best_fitness,
            'fitness_history': self.fitness_history,
            'algorithm': 'Genetic Algorithm'
        }