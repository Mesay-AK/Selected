# Benchmarking Nature-Inspired Metaheuristics for Neuroevolution in Sparse-Reward RL

This project evaluates nature-inspired algorithms (Genetic Algorithm, Particle Swarm Optimization, Simulated Annealing) against Proximal Policy Optimization (PPO) for neuroevolution in sparse-reward reinforcement learning tasks.

## Project Structure

```
├── algorithms/          # Metaheuristic implementations
│   ├── genetic_algorithm.py
│   ├── particle_swarm.py
│   ├── simulated_annealing.py
│   └── ppo_baseline.py
├── environments/        # RL environments
│   └── sparse_reward_env.py
├── utils/              # Utilities
│   ├── neural_network.py
│   ├── fitness.py
│   └── visualization.py
├── experiments/        # Experiment runners
│   └── benchmark.py
├── results/            # Output directory for results
└── requirements.txt
```

## Installation

```bash
pip install -r requirements.txt
```

## Running Experiments

```bash
python experiments/benchmark.py
```

## Results

Results will be saved in the `results/` directory, including:
- Convergence curves (Fitness vs. Iterations)
- Statistical significance tests (Wilcoxon rank-sum)
- Performance comparisons