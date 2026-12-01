# src/models/neuro_symbolic.py
import torch
import torch.nn as nn
from data.preprocessing.multi_discretizer import MultiFeatureDiscretizer

from rules.engine import RuleEngine
from rules.predicates import Predicate
from rules.rule_layer import FuzzyRule


class NeuroSymbolicFraudModel(nn.Module):
    """
    Hybrid model: Learnable Discretizer -> Rule Engine.
    Currently without MLP backbone (we'll add it later), to check how pure rules perform on the task.
    """
    def __init__(
        self, 
        n_features: int, 
        n_bins: int = 16, 
        n_rules: int = 10
    ):
        super().__init__()
        self.n_features = n_features
        self.n_bins = n_bins
        
        # 1. Discretizer (converts numbers to soft bins)
        self.discretizer = MultiFeatureDiscretizer(
            n_features=n_features, 
            n_bins=n_bins
        )

        self.mlp = nn.Sequential(
            nn.Linear(n_features, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )
        
        # 2. Initialize N rules randomly.
        # (Later we will make rules learnable/inducible)
        rules = []
        for _ in range(n_rules):
            # Each rule consists of 2 predicates (feature + bin)
            p1 = Predicate(
                feature_idx=torch.randint(0, n_features, (1,)).item(),
                bin_idx=torch.randint(0, n_bins, (1,)).item()
            )
            p2 = Predicate(
                feature_idx=torch.randint(0, n_features, (1,)).item(),
                bin_idx=torch.randint(0, n_bins, (1,)).item()
            )
            rules.append(FuzzyRule([p1, p2]))
            
        self.rule_engine = RuleEngine(rules)
        self.input_bn = nn.BatchNorm1d(n_features)
        
        # 3. Final layer (sigmoid) for obtaining probability [0, 1]
        self.sigmoid = nn.Sigmoid()
        self.bias = nn.Parameter(torch.tensor(0.0))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # x: (batch, n_features) — raw numerical features
        x_discrete = self.discretizer(x)     # (batch, n_features, n_bins)
        logits_mlp = self.mlp(x)                  # (batch, 1)
        score, rule_outputs = self.rule_engine(x_discrete)
        logits = logits_mlp + score + self.bias   # гибрид
        prob = self.sigmoid(logits)
        return prob, rule_outputs