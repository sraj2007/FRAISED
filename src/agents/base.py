"""
Base agent interface. The key federation requirement: get_weights() / set_weights()
so Flower can extract and inject model parameters as lists of numpy arrays.
"""
from __future__ import annotations
from typing import List
import numpy as np
import torch
import torch.nn as nn


class MLP(nn.Module):
    """Simple MLP trunk used by both DQN and PPO."""
    def __init__(self, in_dim: int, out_dim: int, hidden=(128, 128)):
        super().__init__()
        layers = []
        last = in_dim
        for h in hidden:
            layers += [nn.Linear(last, h), nn.ReLU()]
            last = h
        layers += [nn.Linear(last, out_dim)]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class BaseAgent:
    """Common weight get/set for Flower federation."""
    def __init__(self):
        self.model: nn.Module | None = None

    def get_weights(self) -> List[np.ndarray]:
        """Return model parameters as a list of numpy arrays (Flower format)."""
        return [p.detach().cpu().numpy() for p in self.model.parameters()]

    def set_weights(self, weights: List[np.ndarray]):
        """Load parameters from a list of numpy arrays (Flower format)."""
        for p, w in zip(self.model.parameters(), weights):
            p.data = torch.tensor(w, dtype=p.dtype, device=p.device)

    def store_global_weights(self):
        """Save a snapshot of the current model parameters as the FedProx global reference."""
        self._global_params = [p.detach().clone() for p in self.model.parameters()]

    def proximal_loss(self) -> torch.Tensor:
        """Compute (mu_p/2) * ||theta - theta_global||^2 for FedProx regularization.
        Returns 0 when mu_p is 0 or global weights have not been stored."""
        if not hasattr(self, 'mu_p') or self.mu_p == 0.0:
            return torch.tensor(0.0, device=next(self.model.parameters()).device)
        if self.mu_p > 0.0 and (not hasattr(self, '_global_params') or self._global_params is None):
            raise RuntimeError("FedProx: global reference not initialized but mu_p > 0")
        if not hasattr(self, '_global_params') or self._global_params is None:
            return torch.tensor(0.0, device=next(self.model.parameters()).device)
        prox = torch.tensor(0.0, device=next(self.model.parameters()).device)
        for p, g in zip(self.model.parameters(), self._global_params):
            prox = prox + (p - g).pow(2).sum()
        return (self.mu_p / 2.0) * prox
