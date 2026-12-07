import json

import numpy as np
from src.data.loaders.registry import get_loader
from src.data.preprocessing.discretizer import LearnableDiscretizer

df = get_loader("ieee_cis", data_dir="data/raw").load()
amt_log = np.log1p(df["TransactionAmt"].values)
y = df["isFraud"].values

disc = LearnableDiscretizer(n_bins=16)
disc.init_from_data(amt_log)

fraude_rate_by_hour = []

boundaries_raw = np.expm1(disc.boundaries.detach().numpy()).tolist()
with open("configs/amt_boundaries.json", "w") as f:
    json.dump({"boundaries_raw": boundaries_raw}, f, indent=2)

print("Saved boundaries:", [round(b, 1) for b in boundaries_raw])