# Project Documentation: Benchmarking Nature-Inspired Metaheuristics for Neuroevolution

## 1. Problem Definition

### 1.1 Neuroevolution for Sparse-Reward Reinforcement Learning

**Objective:** Evolve neural network policies that maximize performance in sparse-reward reinforcement learning environments.

**Mathematical Formulation:**
- **Environment:** Markov Decision Process (MDP) defined by tuple (S, A, P, R, γ)
  - S: State space
  - A: Action space  
  - P: Transition probability P(s'|s,a)
  - R: Reward function (sparse: R(s,a) ∈ {0, r_success})
  - γ: Discount factor

- **Policy:** Neural network π_θ(a|s) parameterized by weights θ ∈ ℝᵈ

- **Fitness Function:**
  ```
  Fitness(θ) = (1/N) · Σᵢ₌₁ᴺ Rᵢ(θ)
  ```
  where:
  - N: Number of evaluation episodes
  - Rᵢ(θ): Return (cumulative reward) of episode i under policy π_θ
  
  For sparse-reward environments, Rᵢ(θ) ∈ {0, r_success} where r_success is only received upon task completion.

- **Optimization Goal:**
  ```
  θ* = argmax_θ Fitness(θ)
  ```

### 1.2 Neural Network Encoding

**Weight Vector Encoding:**
- Network weights: W = {W₁, W₂, ..., Wₙ} where each Wᵢ is a weight matrix
- Encoded vector: θ = flatten(W) ∈ ℝᵈ where d = Σᵢ |Wᵢ|
- Decoding: W = reshape(θ) back to original weight matrices

**Architecture:**
- Input layer: Observation space dimension (e.g., 4 for CartPole)
- Hidden layers: 2 layers × 64 neurons, ReLU activation
- Output layer: Action space dimension (e.g., 2 for CartPole), logits
- Total parameters: d = 4×64 + 64 + 64×64 + 64 + 64×2 + 2 = 4,738

## 2. Algorithms

### 2.1 Genetic Algorithm (GA)

**Mathematical Definition:**
- Population: P(t) = {θ₁, θ₂, ..., θₙ} where each θᵢ ∈ ℝᵈ
- Fitness: f(θᵢ) = FitnessEvaluator(π(θᵢ))

**Operators:**
1. **Selection:** Tournament selection of size k
   ```
   parent = argmax{f(θⱼ) | j ∈ random_sample(P, k)}
   ```

2. **Crossover (Uniform):**
   ```
   offspring₁ = mask ⊙ parent₁ + (1 - mask) ⊙ parent₂
   offspring₂ = mask ⊙ parent₂ + (1 - mask) ⊙ parent₁
   ```
   where mask ~ Bernoulli(0.5)

3. **Mutation (Gaussian):**
   ```
   θ' = θ + ε, where ε ~ N(0, σ²) with probability p_mut
   ```

4. **Elitism:** Preserve top k individuals

**Pseudocode:**
```
1. Initialize population P(0) ~ Uniform(bounds)
2. For t = 1 to max_iterations:
   a. Evaluate fitness f(θᵢ) for all θᵢ ∈ P(t)
   b. Select parents for mating
   c. Create offspring via crossover
   d. Apply mutation to offspring
   e. Select survivors (elitism + offspring)
   f. P(t+1) = survivors
3. Return best individual
```

**Hyperparameters:**
- Population size: 30
- Mutation rate: 0.1
- Mutation strength (σ): 0.1
- Crossover rate: 0.7
- Elitism: 2 individuals
- Bounds: [-1.0, 1.0]

### 2.2 Particle Swarm Optimization (PSO)

**Mathematical Definition:**
- Swarm: S = {x₁, x₂, ..., xₙ} where each xᵢ ∈ ℝᵈ is a particle
- Velocity: vᵢ ∈ ℝᵈ represents particle velocity
- Personal best: pᵢ = argmax{f(xᵢ(t))} for t ≤ current_iteration
- Global best: g = argmax{f(xᵢ)} over all particles and iterations

**Velocity Update (Standard PSO):**
```
vᵢ(t+1) = w·vᵢ(t) + c₁·r₁·(pᵢ - xᵢ(t)) + c₂·r₂·(g - xᵢ(t))
xᵢ(t+1) = xᵢ(t) + vᵢ(t+1)
```

where:
- w: Inertia weight (0.7)
- c₁: Cognitive coefficient (1.5)
- c₂: Social coefficient (1.5)
- r₁, r₂: Random vectors ~ U(0,1)

**Pseudocode:**
```
1. Initialize swarm positions xᵢ(0) ~ Uniform(bounds)
2. Initialize velocities vᵢ(0) = 0
3. Evaluate fitness and set pᵢ = xᵢ(0), g = argmax{f(xᵢ(0))}
4. For t = 1 to max_iterations:
   a. Update velocities: vᵢ(t+1) = w·vᵢ(t) + c₁·r₁·(pᵢ - xᵢ(t)) + c₂·r₂·(g - xᵢ(t))
   b. Clip velocities to v_max
   c. Update positions: xᵢ(t+1) = xᵢ(t) + vᵢ(t+1)
   d. Clip positions to bounds
   e. Evaluate fitness
   f. Update personal bests: pᵢ = xᵢ(t+1) if f(xᵢ(t+1)) > f(pᵢ)
   g. Update global best: g = xᵢ(t+1) if f(xᵢ(t+1)) > f(g)
5. Return g
```

**Hyperparameters:**
- Swarm size: 20
- Inertia weight (w): 0.7
- Cognitive coefficient (c₁): 1.5
- Social coefficient (c₂): 1.5
- Maximum velocity: 0.2 (relative to search space)
- Bounds: [-1.0, 1.0]

### 2.3 Simulated Annealing (SA)

**Mathematical Definition:**
- Current state: x(t) ∈ ℝᵈ (current weight vector)
- Energy: E(x) = -fitness(x) (lower is better)
- Neighborhood: Generate candidate x' = x + ε where ε ~ N(0, σ²)
- Acceptance probability: P(accept) = min(1, exp(-(E(x') - E(x))/T))

**Temperature Schedule (Exponential Decay):**
```
T(t) = T₀ · αᵗ
```

where:
- T₀: Initial temperature (100.0)
- α: Cooling rate (0.95)
- t: Current iteration

**Metropolis Acceptance Criterion:**
```
P(accept x' | x) = {
  1.0                    if fitness(x') > fitness(x)
  exp(Δfitness / T)      otherwise
}
```

**Pseudocode:**
```
1. Initialize x(0) ~ Uniform(bounds)
2. Evaluate fitness(x(0))
3. Set x_best = x(0), fitness_best = fitness(x(0))
4. Set T = T₀
5. For t = 1 to max_iterations:
   a. Generate neighbor: x' = x(t) + ε, where ε ~ N(0, σ²)
   b. Clip x' to bounds
   c. Evaluate fitness(x')
   d. Calculate acceptance probability: p = min(1, exp((fitness(x') - fitness(x(t)))/T))
   e. Accept x' with probability p: if random() < p, x(t+1) = x', else x(t+1) = x(t)
   f. Update best: if fitness(x(t+1)) > fitness_best, x_best = x(t+1), fitness_best = fitness(x(t+1))
   g. Cool down: T = T · α
6. Return x_best
```

**Hyperparameters:**
- Initial temperature (T₀): 100.0
- Cooling rate (α): 0.95
- Mutation strength (σ): 0.1
- Bounds: [-1.0, 1.0]

### 2.4 Proximal Policy Optimization (PPO) - Baseline

**Mathematical Definition:**
- Policy: π_θ(a|s) parameterized by θ
- Value function: V^π(s) = E[Σₜ₌₀^∞ γᵗrₜ | s₀=s, π]
- Advantage: A^π(s,a) = Q^π(s,a) - V^π(s)

**PPO Objective (Clipped):**
```
L(θ) = E[min(
    r(θ)·A^π_old(s,a),
    clip(r(θ), 1-ε, 1+ε)·A^π_old(s,a)
)] - c_v · L_v(θ) + c_e · H(π_θ)
```

where:
- r(θ) = π_θ(a|s) / π_θ_old(a|s): Importance sampling ratio
- ε: Clipping parameter (0.2)
- L_v(θ): Value function loss (MSE)
- H(π_θ): Policy entropy
- c_v: Value coefficient (0.5)
- c_e: Entropy coefficient (0.01)

**Generalized Advantage Estimation (GAE):**
```
δₜ = rₜ + γ·V(sₜ₊₁) - V(sₜ)
A^π_GAE(sₜ, aₜ) = Σₗ₌₀^∞ (γλ)ˡ · δₜ₊ₗ
```

where λ = 0.95 is the GAE parameter.

**Pseudocode:**
```
1. Initialize policy network π_θ and value network V_φ
2. For iteration = 1 to max_iterations:
   a. Collect trajectories using π_θ
   b. Compute returns and advantages using GAE
   c. For epoch = 1 to n_epochs:
      - Sample batch from collected trajectories
      - Compute policy loss: L_policy = -E[min(r(θ)·A, clip(r(θ), 1-ε, 1+ε)·A)]
      - Compute value loss: L_value = E[(V(s) - R)²]
      - Compute entropy: H = E[-log π_θ(a|s)]
      - Update: θ, φ ← Adam(∇(L_policy + c_v·L_value - c_e·H))
3. Return π_θ
```

**Hyperparameters:**
- Learning rate: 3e-4
- Discount factor (γ): 0.99
- Clipping parameter (ε): 0.2
- Value coefficient (c_v): 0.5
- Entropy coefficient (c_e): 0.01
- Episodes per iteration: 4
- GAE λ: 0.95

## 3. Experimental Setup

### 3.1 Environment

**Sparse-Reward CartPole:**
- Observation space: 4D continuous (cart position, velocity, pole angle, angular velocity)
- Action space: 2 discrete (left, right)
- Sparse reward structure:
  - Reward = 0 for all steps
  - Reward = 100 only if episode lasts 200+ steps (success)
- Maximum episode steps: 500

### 3.2 Hardware and Software

**Software:**
- Python 3.8+
- PyTorch 2.0+
- Gymnasium 0.29+
- NumPy, SciPy, Matplotlib, Seaborn

**Hardware Requirements:**
- CPU: Modern multi-core processor (recommended: 4+ cores)
- RAM: 4GB minimum (8GB recommended)
- GPU: Optional (not required for small networks)

**Note:** Actual hardware specifications depend on user's machine. Results are reproducible across different hardware given same random seeds.

### 3.3 Evaluation Protocol

- **Number of runs:** 10 independent runs per algorithm
- **Random seeds:** Base seed 42, incremented by 1000 per run
- **Fitness evaluation:** Average return over 3 episodes
- **Iterations:** 50 iterations (500 for SA due to single-solution nature)
- **Statistical analysis:** Wilcoxon rank-sum test with α = 0.05

### 3.4 Baseline Parameters

All algorithms use the same:
- Environment: Sparse-reward CartPole
- Network architecture: 2×64 hidden layers
- Weight bounds: [-1.0, 1.0]
- Evaluation episodes: 3 per fitness evaluation
- Random seed: Same base seed for reproducibility

## 4. Results Analysis

### 4.1 Convergence Curves

Convergence curves plot Fitness vs. Iterations for each algorithm:
- Mean fitness across runs (solid line)
- Best fitness across runs (dashed line)
- Shows learning dynamics and convergence behavior

### 4.2 Statistical Significance Tests

**Wilcoxon Rank-Sum Test:**
- Non-parametric test for comparing two independent samples
- Null hypothesis H₀: Two algorithms have identical distributions
- Alternative hypothesis H₁: Distributions differ
- Significance level: α = 0.05
- Test statistic: U = R₁ - n₁(n₁+1)/2 where R₁ is sum of ranks

**Interpretation:**
- p < 0.001: Highly significant (***)
- p < 0.01: Very significant (**)
- p < 0.05: Significant (*)
- p ≥ 0.05: Not significant (ns)

### 4.3 Performance Metrics

For each algorithm, report:
- Mean final fitness: Average fitness at final iteration
- Standard deviation: Variability across runs
- Median: Robust measure of central tendency
- Min/Max: Best and worst performance
- Convergence rate: Iterations to reach 90% of final fitness

## 5. Usage Instructions

### 5.1 Installation

```bash
# Install dependencies
pip install -r requirements.txt
```

### 5.2 Running Experiments

```bash
# Run full benchmark
python experiments/benchmark.py
```

### 5.3 Customizing Experiments

Edit `experiments/benchmark.py` to modify:
- Number of runs (`n_runs`)
- Max iterations (`max_iterations`)
- Algorithm hyperparameters
- Environment settings

### 5.4 Viewing Results

Results are saved in `results/` directory:
- `convergence_curves.png`: Fitness vs. Iterations
- `fitness_boxplot.png`: Distribution of final fitness
- `results_summary.json`: Numerical results and statistical tests

## 6. Expected Outcomes

### 6.1 Research Questions

1. **Competitiveness:** Do nature-inspired algorithms remain competitive with PPO in sparse-reward settings?
2. **Convergence:** Which algorithms converge faster?
3. **Robustness:** Which algorithms are more robust (lower variance)?
4. **Sample Efficiency:** How many function evaluations are needed?

### 6.2 Hypotheses

- **GA:** May struggle with sparse rewards due to population-based exploration
- **PSO:** Should converge faster than GA due to swarm intelligence
- **SA:** May be slow but can escape local optima with high temperature
- **PPO:** Should perform well due to policy gradient and value function learning

### 6.3 Discussion Points

1. **Sparse Rewards:** Nature-inspired algorithms must handle sparse rewards without gradient information
2. **Exploration vs. Exploitation:** Trade-off between exploration and exploitation
3. **Scalability:** How algorithms scale to larger networks or more complex environments
4. **Computational Cost:** Function evaluations vs. training time

## 7. References

1. Schulman, J., et al. "Proximal Policy Optimization Algorithms." arXiv:1707.06347, 2017.
2. Goldberg, D. E. "Genetic Algorithms in Search, Optimization and Machine Learning." Addison-Wesley, 1989.
3. Kennedy, J., & Eberhart, R. "Particle Swarm Optimization." IEEE International Conference on Neural Networks, 1995.
4. Kirkpatrick, S., et al. "Optimization by Simulated Annealing." Science, 220(4598), 671-680, 1983.
5. Stanley, K. O., et al. "Real-time Neuroevolution in the NERO Video Game." IEEE Transactions on Evolutionary Computation, 2005.