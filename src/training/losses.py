# src/training/losses.py
import torch
import torch.nn as nn
import torch.nn.functional as F

class FocalLoss(nn.Module):
    """
    Focal Loss for imbalanced classes.
    Reduces the weight of easy examples and focuses the model on hard examples (fraud).
    """
    def __init__(self, alpha: float = 0.25, gamma: float = 2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, probs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        # probs: (batch, 1) — вероятности после Sigmoid [0, 1]
        # targets: (batch, 1) — 0.0 или 1.0
        
        # Limit to avoid log(0)
        eps = 1e-7
        probs = torch.clamp(probs, eps, 1.0 - eps)
        
        # BCE
        bce = -targets * torch.log(probs) - (1 - targets) * torch.log(1 - probs)
        
        # Focal modulating factor
        p_t = targets * probs + (1 - targets) * (1 - probs)
        focal_weight = (1 - p_t) ** self.gamma
        
        # Alpha balancing
        alpha_t = targets * self.alpha + (1 - targets) * (1 - self.alpha)
        
        loss = alpha_t * focal_weight * bce
        return loss.mean()