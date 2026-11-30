"""Discretization of numerical features for rule induction.

LearnableDiscretizer — layer with learnable bin boundaries.
Initial boundaries are set by quantiles (data-driven),
then they move with gradient descent.
"""
import numpy as np
import torch
import torch.nn as nn


class LearnableDiscretizer(nn.Module):
    """
    Discretizes a numerical feature into n_bins intervals.
    Boundaries are learnable parameters.

    Forward:
        x: (batch,) raw values
        return: (batch, n_bins) one-hot-ish soft assignment
    """

    def __init__(
        self,
        n_bins: int = 16,
        init_range: tuple[float, float] = (-5.0, 5.0),
        temperature: float = 1.0,
    ):
        super().__init__()
        self.n_bins = n_bins
        self.temperature = temperature

        # n_bins - 1 internal boundaries, steady initialized 
        init_boundaries = torch.linspace(init_range[0], init_range[1], n_bins - 1)
        self.boundaries = nn.Parameter(init_boundaries)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (batch,)
        return: (batch, n_bins) — soft assignment (differentiable)
        """
        # Distance from x to each boundary
        # shape: (batch, n_bins - 1)
        diff = x.unsqueeze(-1) - self.boundaries.unsqueeze(0)

        # Sigmoid with temperature: approximation to step function
        # cumsum gives "how many boundaries have been passed" → bin number
        soft_bins = torch.sigmoid(diff / self.temperature).sum(dim=-1)

        # Round to one-hot through softmax over bins
        # shape: (batch, n_bins)
        bin_centers = torch.arange(self.n_bins, device=x.device).float()
        logits = -((soft_bins.unsqueeze(-1) - bin_centers) ** 2) / self.temperature
        return torch.softmax(logits, dim=-1)

    def init_from_data(self, x: np.ndarray):
        """Initialize boundaries with data quantiles."""
        quantiles = np.linspace(0, 100, self.n_bins + 1)[1:-1]
        boundaries = np.percentile(x, quantiles)
        with torch.no_grad():
            self.boundaries.copy_(torch.tensor(boundaries, dtype=torch.float32))