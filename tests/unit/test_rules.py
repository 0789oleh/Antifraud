# scripts/train_baseline.py
import torch
from torch.utils.data import DataLoader
from src.data.loaders.registry import get_loader
from src.data.splits.temporal import temporal_split
from src.data.datasets.fraud_dataset import FraudDataset
from src.models.neuro_symbolic import NeuroSymbolicFraudModel
from src.training.trainer import Trainer
# Добавляем импорты для ручных правил
from src.rules.predicates import Predicate
from src.rules.rule_layer import FuzzyRule
from src.rules.engine import RuleEngine

def main():
    print("1. Loading data...")
    df = get_loader("ieee_cis", data_dir="data/raw").load()
    df = df.head(50_000)
    
    print("2. Splitting...")
    split = temporal_split(df, val_size=0.2, test_size=0.0)
    
    # Используем 2 фичи для простоты
    feature_cols = ["TransactionAmt", "card1"]
    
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
    manual_rules = [
        FuzzyRule([Predicate(0, 0)], rule_weight=1.0),   # IF amount in bin 0
        FuzzyRule([Predicate(0, 1)], rule_weight=1.0),   # IF amount in bin 1
        FuzzyRule([Predicate(0, 2)], rule_weight=1.0),   # IF amount in bin 2
        FuzzyRule([Predicate(0, 10)], rule_weight=1.0),  # IF amount in bin 10
        # Можно добавить комбинацию: IF amount in bin 0 AND card1 in bin 5
        # Но для начала хватит и одиночных
    ]
    
    # Заменяем пустой движок на наш
    model.rule_engine = RuleEngine(manual_rules)
    model.rule_engine = model.rule_engine.to("cuda" if torch.cuda.is_available() else "cpu")

    print("4. Training...")
    # ... далее как было (Trainer) ...