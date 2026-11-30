import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


class FraudDataset(Dataset):
    """
    PyTorch Dataset for fraud transactions.
    
    Accepts a DataFrame and a list of column names. Returns:
    - x: (n_features,) float32
    - y: scalar float32 (0.0 or 1.0)
    """
    def __init__(
        self, 
        df: pd.DataFrame, 
        feature_cols: list[str], 
        target_col: str = "isFraud"
        
    ):
        self.X = df[feature_cols].fillna(df[feature_cols].median()).values.astype(np.float32)
        self.y = df[target_col].values.astype(np.float32)

        
        # Protection from NaN: in a real project it would be better to fill with median,
        # but for the first run we'll just replace with 0
        self.X = np.nan_to_num(self.X, nan=0.0)

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return (
            torch.tensor(self.X[idx], dtype=torch.float32),
            torch.tensor(self.y[idx], dtype=torch.float32).unsqueeze(0)
        )
