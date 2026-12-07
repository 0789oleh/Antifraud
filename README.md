# Neuro-Symbolic Fraud Detection

Fraud detection with **differentiable rule induction** and **built-in explainability**.

> Traditional ML models are black boxes. Regulators and fraud analysts need to know *why* a transaction was flagged. This project learns interpretable rules from data — not hand-written by analysts — and explains every decision in real time.

## Why Neuro-Symbolic?

| Approach | ROC-AUC | PR-AUC | Explainability |
|---|---|---|---|
| LogReg (baseline) | 0.50 | 0.03 | None |
| **Neuro-Symbolic (this)** | **0.64** | **0.09** | **Built-in** |
| XGBoost (reference) | ~0.90 | ~0.50 | Post-hoc (SHAP) |

The model doesn't just score transactions — it outputs **which rules fired** and **with what weight**, in the same forward pass.

## Status

🚧 In active development. Milestones:

- [x] Data loading (IEEE-CIS, 50k subset)
- [x] Temporal split
- [x] Learnable discretizer
- [x] MLP backbone (ROC-AUC 0.753)
- [ ] Rule learner (disabled: hour-bins no signal, max 1.35× baseline)
- [ ] Streamlit demo

## Quickstart

```bash
# 1. Install uv (if not already)
curl -LsSf https://astral.sh/uv/install.sh | sh

# 2. Install dependencies
uv sync

# 3. Download IEEE-CIS data into data/raw/
#    https://www.kaggle.com/c/ieee-fraud-detection/data

# 4. Load and inspect
uv run python -c "
from src.data.loaders.registry import get_loader
df = get_loader('ieee_cis', data_dir='data/raw').load()
print('Shape:', df.shape)
print('Fraud rate:', round(df['isFraud'].mean(), 4))
"

# 5. Run tests
uv run pytest
```

## Architecture

```mermaid
flowchart LR
    A["Raw CSV"] --> B["Loaders"]
    B --> C["Temporal Split"]
    C --> D["Discretizer"]
    D --> E["Rule Learner"]
    E --> F["Neural Backbone"]
    F --> G["Decision"]
    E --> H["Explanation"]
```

```bash
src/
├── data/
│   ├── loaders/         # IEEE-CIS, synthetic
│   ├── splits/          # temporal split with embargo
│   ├── preprocessing/   # learnable discretizer
│   └── features/        # hour, velocity, behavioral
├── models/              # neural backbones (WIP)
├── rules/               # differentiable rule induction (WIP)
├── training/            # training loops (WIP)
└── inference/           # FastAPI serving (WIP)
```

```mermaid
sequenceDiagram
    participant C as Client
    participant A as FastAPI
    participant M as Model
    participant D as Discretizer
    participant R as Rule Engine

    C->>A: POST /predict {tx_data}
    A->>M: forward(tx_tensor)
    M->>D: discretize(features)
    D-->>M: soft bins
    M->>R: evaluate(bins)
    R-->>M: rule scores
    M-->>A: {prob, fired_rules}
    A-->>C: {fraud_score: 0.87, rules: [...]}
```

## Dataset


IEEE-CIS Fraud Detection (Vesta Corporation):

590,540 transactions × 434 features

Fraud rate: 3.5%

Identity coverage: 24.4%

Time span: 182 days

Expected memory after dtype optimization: ~1.1 GB.


## Design Decisions


Temporal split, not random — random split leaks future information via velocity features.

Learnable discretization — fixed bins can't adapt to fraud regime shifts.

Entropy penalty on rule weights — prevents weight collapse (one rule dominating).

Log1p transform on amount — heavy-tailed distribution, raw bins would be useless.

See docs/adr/ for detailed Architecture Decision Records (WIP).


## Debugging log

1. **Collapse to constant** (`probs std=0.001`, `unique=8`) — cause: BCELoss without pos_weight + 2 features. Fix: MLP backbone + `D1`.
2. **`bin_fraud_rates = {}`** — cause: missing assignment. Fix: `bin_fraud_rates[int(b)] = ...`.
3. **ROC-AUC 0.45** — cause: rule on bin 9 (93% data, baseline rate). Fix: remove fallback, `high_risk_bins = []`.
4. **ROC-AUC 0.4617 after adding D4/D10/C1/C13** — cause: heavy tails (std 170), `fillna(median)` creates fake cluster. Fix: `fillna(-1)` + `log1p` + `clip(99%)`.
5. **ROC-AUC 0.639** — 7 features, `fillna(median)`.
6. **ROC-AUC 0.753** — 12 features: `log_amt`, `log_D*`, `log_C*`, `ProductCD` one-hot.
7. **ROC-AUC 0.72 after `card6`** — cause: multicollinearity with `ProductCD` (credit ↔ card-not-present). Fix: remove `card6` or use interaction.