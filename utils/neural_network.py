"""
Neural Network Utilities for Neuroevolution

Defines the policy network architecture and weight encoding/decoding
for neuroevolution algorithms.
"""

import torch
import torch.nn as nn
import numpy as np


class PolicyNetwork(nn.Module):
    """
    Simple feedforward neural network policy for continuous/discrete action spaces.
    
    Architecture:
    - Input: Observation space dimension
    - Hidden: 2 layers with 64 neurons each, ReLU activation
    - Output: Action space dimension (discrete: logits, continuous: mean)
    """
    
    def __init__(self, input_dim, output_dim, continuous_action=False, hidden_dim=64):
        super(PolicyNetwork, self).__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.continuous_action = continuous_action
        self.hidden_dim = hidden_dim
        
        # Define network layers
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, output_dim)
        
        # Activation functions
        self.activation = nn.ReLU()
        
    def forward(self, x):
        """Forward pass through the network."""
        x = torch.tensor(x, dtype=torch.float32)
        x = self.activation(self.fc1(x))
        x = self.activation(self.fc2(x))
        x = self.fc3(x)
        
        if self.continuous_action:
            return torch.tanh(x)  # Bounded continuous actions
        else:
            return x  # Logits for discrete actions
    
    def get_action(self, observation):
        """Sample an action from the policy given an observation."""
        logits = self.forward(observation)
        
        if self.continuous_action:
            # For continuous actions, return the output directly (or add noise for exploration)
            return logits.detach().numpy()
        else:
            # For discrete actions, sample from softmax distribution
            probs = torch.softmax(logits, dim=-1)
            action = torch.multinomial(probs, 1).item()
            return action


class WeightEncoder:
    """
    Encodes/decodes neural network weights to/from a flat vector representation
    for use in metaheuristic optimization.
    
    Mathematical Definition:
    - Network weights: W = {W₁, W₂, ..., Wₙ} where each Wᵢ is a weight matrix
    - Encoded vector: θ = flatten(W) ∈ ℝᵈ where d = Σᵢ |Wᵢ|
    - Decoding: W = reshape(θ) back to original weight matrices
    """
    
    def __init__(self, network: PolicyNetwork):
        self.network = network
        self.dimension = self._count_parameters()
        
    def _count_parameters(self):
        """Count total number of parameters in the network."""
        return sum(p.numel() for p in self.network.parameters())
    
    def encode(self, network=None):
        """
        Encode network weights to a flat numpy array.
        
        Returns:
            numpy.ndarray: Flattened weight vector of dimension d
        """
        if network is None:
            network = self.network
            
        params = []
        for param in network.parameters():
            params.append(param.data.cpu().numpy().flatten())
        
        return np.concatenate(params)
    
    def decode(self, weight_vector, network=None):
        """
        Decode a flat weight vector back into network weights.
        
        Args:
            weight_vector: numpy.ndarray, flattened weight vector
            network: PolicyNetwork instance (if None, modifies self.network)
            
        Returns:
            PolicyNetwork: Network with decoded weights
        """
        if network is None:
            network = self.network
            
        # Convert to torch tensor
        weight_vector = torch.tensor(weight_vector, dtype=torch.float32)
        
        # Split and reshape according to layer dimensions
        idx = 0
        for param in network.parameters():
            param_size = param.numel()
            param.data = weight_vector[idx:idx + param_size].reshape(param.data.shape)
            idx += param_size
        
        return network
    
    def create_network_from_weights(self, weight_vector):
        """Create a new network instance with given weights."""
        network = PolicyNetwork(
            self.network.input_dim,
            self.network.output_dim,
            self.network.continuous_action,
            self.network.hidden_dim
        )
        return self.decode(weight_vector, network)


def count_network_parameters(input_dim, output_dim, hidden_dim=64):
    """Calculate total number of parameters in the policy network."""
    # Layer 1: input_dim -> hidden_dim + bias
    layer1 = input_dim * hidden_dim + hidden_dim
    # Layer 2: hidden_dim -> hidden_dim + bias
    layer2 = hidden_dim * hidden_dim + hidden_dim
    # Layer 3: hidden_dim -> output_dim + bias
    layer3 = hidden_dim * output_dim + output_dim
    return layer1 + layer2 + layer3