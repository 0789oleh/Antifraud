import torch
from torch.utils.data import DataLoader

from data.datasets.fraud_datasets import FraudDataset
from data.loaders.registry import get_loader
from data.splits.temporal import temporal_split
from models.neuro_symbolic import NeuroSymbolicFraudModel
from rules.engine import RuleEngine
from rules.predicates import Predicate
from rules.rule_layer import FuzzyRule
from training.trainer import Trainer


def main():
    print("1. Loading data...")
     # Загрузка данных
    df = get_loader("ieee_cis", data_dir="data/raw").load()
    df = df.head(50_000)
    
    # Добавляем временные фичи
    from data.features.temporal import add_temporal_features
    df = add_temporal_features(df)
    
    # ...
    # Не забудь добавить 'hour' в feature_cols!
    import numpy as np
    df["log_amt"] = np.log1p(df["TransactionAmt"])
    for col in ["D1", "D4", "D10", "D15", "C1", "C13"]:
        df[col] = df[col].fillna(-1)
        df[f"log_{col}"] = np.log1p(df[col].clip(lower=0))  # log1p(-1) = nan → clip

    # --- Категориальные: one-hot ProductCD ---
    for val in ["W", "H", "C", "S", "R"]:
        df[f"ProductCD_{val}"] = (df["ProductCD"] == val).astype(np.float32)

    

    # --- Финальный список: ТОЛЬКО числовые ---
    feature_cols = [
        "log_amt",
        "log_D1", "log_D4", "log_D10", "log_D15",
        "log_C1", "log_C13",
        "ProductCD_W", "ProductCD_H", "ProductCD_C", "ProductCD_S", "ProductCD_R",
    ]
    
    
    print("2. Splitting...")
    split = temporal_split(df, val_size=0.2, test_size=0.0)
    
    train_ds = FraudDataset(split.train, feature_cols=feature_cols)
    val_ds = FraudDataset(split.val, feature_cols=feature_cols)
    
    train_loader = DataLoader(train_ds, batch_size=256, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=256, shuffle=False)
    
    print(f"Train size: {len(train_ds)}, Val size: {len(val_ds)}")
    print(f"Fraud rate: {train_ds.y.mean():.4f}")

    print("3. Initializing model...")
    # Создаем модель, но БЕЗ случайных правил
    model = NeuroSymbolicFraudModel(
        n_features=len(feature_cols),
        n_bins=16,
        n_rules=0  # <--- Пока 0, заполним вручную
    )
    
    # Создаем правила вручную. 
    # Индексы бинов мы знаем из анализа (bin 0 = очень мелкие, bin 10 = 100-109 рублей)
    # feature_idx=0 -> TransactionAmt, feature_idx=1 -> card1
    # manual_rules = [
    # # Мелкие суммы (бины 0, 1, 2)
    #     FuzzyRule([RangePredicate(0, [0, 1, 2])], rule_weight=1.0),
    #     # Средние суммы (бины 5, 6, 7)
    #     FuzzyRule([RangePredicate(0, [5, 6, 7])], rule_weight=1.0),
    #     # Крупные суммы (бины 12, 13, 14)
    #     FuzzyRule([RangePredicate(0, [12, 13, 14])], rule_weight=1.0),
    # ]

    manual_rules = []  # high_risk и low_risk пустые
    
    # Заменяем пустой движок на наш
    model.rule_engine = RuleEngine(manual_rules)
    model.rule_engine = model.rule_engine.to("cuda" if torch.cuda.is_available() else "cpu")

    print("4. Training...")
    trainer = Trainer(model, train_loader, val_loader, lr=1e-3, device="cuda" if torch.cuda.is_available() else "cpu")
    
    # Обучаем всего 3 эпохи для проверки
    trainer.fit(epochs=3)

    # Посмотреть, что модель выдает
    model.eval()
    model.eval()
    with torch.no_grad():
        X_sample, y_sample = next(iter(val_loader))
        probs, rule_outputs = model(X_sample)
    
        print("X_sample[:5]:\n", X_sample[:5].cpu().numpy())
        print("y_sample[:5]:", y_sample[:5].cpu().numpy().flatten())
        print("probs std:", probs.std().item())          # ~0 → коллапс
        print("probs unique:", torch.unique(probs).numel())
        print("probs[:10]:", probs[:10].cpu().numpy().flatten())
        print("rule_outputs shape:", rule_outputs.shape)  # (batch, n_rules)?
        print("rule_outputs[:5]:\n", rule_outputs[:5].cpu().numpy())

        # Прогони весь val и посмотри распределение
        all_probs = []
        with torch.no_grad():
            for X, y in val_loader:
                p, _ = model(X)
                all_probs.append(p.cpu())
        all_probs = torch.cat(all_probs)
        print("Val probs std:", all_probs.std().item())
        print("Val probs min/max:", all_probs.min().item(), all_probs.max().item())

    print("5. Finding risky bins...")
    import numpy as np
    
    # 1. Берем train данные (сырые значения TransactionAmt и таргеты)
    train_amt = train_ds.X[:, 0]
    train_y = train_ds.y
    
    # 2. Достаем границы бинов из дискретизатора (возвращаем из log1p в рубли)
    # model.discretizer.discretizers[0] — это дискретизатор для первой фичи (TransactionAmt)
    boundaries_log = model.discretizer.discretizers[0].boundaries.detach().numpy()
    boundaries_raw = np.expm1(boundaries_log)
    
    # 3. Распределяем транзакции по бинам (0, 1, 2, ..., 15)
        # Найдем бины, которые покрывают наибольшее количество транзакций
    import numpy as np
    boundaries = np.expm1(model.discretizer.discretizers[0].boundaries.detach().numpy())
    bin_indices = np.digitize(train_ds.X[:, 0], boundaries)
    
    # Берем бины, которые покрывают хотя бы 5% транзакций
    unique, counts = np.unique(bin_indices, return_counts=True)
    frequent_bins = unique[counts > len(train_ds.X) * 0.05].tolist()
    
    print(f"Frequent bins: {frequent_bins}")
    
    manual_rules = [
        FuzzyRule([Predicate(0, b)], rule_weight=0.0) for b in frequent_bins
    ]
    model.rule_engine = RuleEngine(manual_rules)
    
    # 4. Считаем fraud rate для каждого бина
    bin_fraud_rates = {}
    for b in np.unique(bin_indices):
        mask = bin_indices == b
        n = mask.sum()
        if n > 190: 
            rate = train_y[mask].mean()
            bin_fraud_rates[int(b)] = rate
            print(f"bin {b}: n={n}, fraud_rate={rate:.4f}")
    
    print(f"Fraud rates per bin: { {k: round(v, 3) for k, v in bin_fraud_rates.items()} }")
    
        # 5. Анализ фрода по бинам
    print("Fraud rates per bin:", {k: round(v, 3) for k, v in bin_fraud_rates.items()})
    
    # Ищем бины с высоким риском (> 4%)
    baseline = train_y.mean()
    high_risk_bins = [b for b, r in bin_fraud_rates.items() 
                  if r > 1.5 * baseline and (bin_indices == b).sum() < 0.5 * len(bin_indices)]


    # Ищем бины с низким риском (< 1.5%)
    low_risk_bins = [b for b, r in bin_fraud_rates.items() 
                 if r < 0.5 * baseline and b not in high_risk_bins]

    
    
        
    print(f"High risk bins: {high_risk_bins}")
    print(f"Low risk bins: {low_risk_bins}")

    print("bin_indices shape:", bin_indices.shape)
    print("train_y shape:", train_y.shape)
    print("unique bins:", np.unique(bin_indices))
    for b in np.unique(bin_indices):
        mask = bin_indices == b
        print(f"b={b}, mask.sum={mask.sum()}, train_y[mask].mean={train_y[mask].mean() if mask.sum()>0 else 'NA'}")

    print("TYPE:", type(bin_fraud_rates), "ID:", id(bin_fraud_rates), "LEN:", len(bin_fraud_rates))
    print("KEYS:", list(bin_fraud_rates.keys()))
    
    # 6. Создаем правила
    manual_rules = []
    
    # Правила для высокого риска (будут увеличивать скор)
    for b in high_risk_bins:
        manual_rules.append(FuzzyRule([Predicate(0, b)], rule_weight=1.0))
        
    # Правила для низкого риска (будут уменьшать скор)
    for b in low_risk_bins:
        manual_rules.append(FuzzyRule([Predicate(0, b)], rule_weight=-1.0))
        
    model.rule_engine = RuleEngine(manual_rules)

    print("6. Training...")
    trainer = Trainer(model, train_loader, val_loader, lr=1e-3)
    trainer.fit(epochs=5)
    
    # --- Проверка предсказаний ---
    print("\n--- Checking predictions ---")
    model.eval()
    with torch.no_grad():
        X_val = torch.tensor(val_ds.X, dtype=torch.float32)
        y_val = torch.tensor(val_ds.y, dtype=torch.float32)
        probs_val, _ = model(X_val)
        probs_val = probs_val.squeeze().numpy()
        y_val = y_val.numpy()

    print(f"Mean score for legit: {probs_val[y_val == 0].mean():.4f}")
    print(f"Mean score for fraud: {probs_val[y_val == 1].mean():.4f}")
    
    # Топ-5 самых высоких скоров
    top_idx = probs_val.argsort()[-5:][::-1]
    print(f"Top-5 highest scores: {probs_val[top_idx].round(4)}")
    print(f"Labels of top-5: {y_val[top_idx]}")

    print("\n--- Evaluation ---")
    from sklearn.metrics import average_precision_score, roc_auc_score
    
    model.eval()
    with torch.no_grad():
        X_val = torch.tensor(val_ds.X, dtype=torch.float32)
        y_val = torch.tensor(val_ds.y, dtype=torch.float32)
        probs_val, _ = model(X_val)
        probs_val = probs_val.squeeze().numpy()
        y_val = y_val.numpy()

    print(f"Mean score for legit: {probs_val[y_val == 0].mean():.4f}")
    print(f"Mean score for fraud: {probs_val[y_val == 1].mean():.4f}")
    
    pr_auc = average_precision_score(y_val, probs_val)
    roc_auc = roc_auc_score(y_val, probs_val)
    
    print(f"Val PR-AUC: {pr_auc:.4f} (baseline ~0.028)")
    print(f"Val ROC-AUC: {roc_auc:.4f}")
    
    top_idx = probs_val.argsort()[-5:][::-1]
    print(f"Top-5 highest scores: {probs_val[top_idx].round(4)}")
    print(f"Labels of top-5: {y_val[top_idx]}")
    print("X[:,1] std:", val_ds.X[:, 1].std())
    print("X[:,1] unique:", len(np.unique(val_ds.X[:, 1])))
    print("feature_cols:", feature_cols)  # что реально подаётся
    print("X[:,1] unique values:", np.unique(val_ds.X[:, 1]))

    logits, rule_outputs = model(X_sample)
    print("logits std:", logits.std().item())        # должно быть > 0
    print("logits unique:", torch.unique(logits).numel())
    print("logits lenght:", logits[:10].detach().numpy())
            
    for col in ["D4", "D10", "D15", "C1", "C13"]:
        if col in df.columns:
            print(f"{col}: NaN = {df[col].isna().mean():.2%}, "
              f"median = {df[col].median():.2f}, "
              f"std = {df[col].std():.2f}, "
              f"unique = {df[col].nunique()}")

if __name__ == "__main__":
    main()