import numpy as np
import torch
import torch.nn as nn

from .discretizer import LearnableDiscretizer


class MultiFeatureDiscretizer(nn.Module):
    """
    Дискретизатор для набора числовых фич.
    Создает отдельный LearnableDiscretizer для каждой колонки.
    """
    def __init__(self, n_features: int, n_bins: int = 16, temperature: float = 1.0):
        super().__init__()
        self.n_features = n_features
        self.n_bins = n_bins
        self.discretizers = nn.ModuleList([
            LearnableDiscretizer(n_bins=n_bins, temperature=temperature)
            for _ in range(n_features)
        ])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, n_features)
        # Возвращает: (batch, n_features, n_bins)
        return torch.stack(
            [d(x[:, i]) for i, d in enumerate(self.discretizers)],
            dim=1,
        )

    def init_from_data(self, X: np.ndarray):
        """
        Инициализация границ по квантилям для каждой фичи.
        X: (n_samples, n_features)
        """
        assert X.shape[1] == self.n_features, \
            f"Expected {self.n_features} features, got {X.shape[1]}"
        
        for i, d in enumerate(self.discretizers):
            d.init_from_data(X[:, i])