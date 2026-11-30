"""Time-based split for fraud detection.

Random split on temporal data → data leakage:
model sees the future and "predicts" the past.
In production, this doesn't work. Only temporal splits.
"""
from dataclasses import dataclass

import pandas as pd


@dataclass
class TemporalSplit:
    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame

    @property
    def sizes(self) -> dict:
        return {
            "train": len(self.train),
            "val": len(self.val),
            "test": len(self.test),
        }


def temporal_split(
    df: pd.DataFrame,
    time_col: str = "TransactionDT",
    val_size: float = 0.15,
    test_size: float = 0.15,
    embargo: int = 0,
) -> TemporalSplit:
    if val_size + test_size >= 1.0:
        raise ValueError("val_size + test_size must be < 1.0")

    df = df.sort_values(time_col).reset_index(drop=True)
    n = len(df)

    # Если test_size == 0, тест не создаем
    if test_size > 0:
        test_start = int(n * (1 - test_size))
        test = df.iloc[test_start:].copy()
    else:
        test_start = n
        test = df.iloc[0:0].copy()  # пустой датафрейм с теми же колонками

    val_start = int(n * (1 - test_size - val_size))

    train = df.iloc[:val_start].copy()
    val = df.iloc[val_start:test_start].copy()

    # Embargo
    if embargo > 0 and not test.empty:
        val_cutoff = train[time_col].max() - embargo
        test_cutoff = val[time_col].max() - embargo
        train = train[train[time_col] <= val_cutoff]
        val = val[(val[time_col] > val_cutoff) & (val[time_col] <= test_cutoff)]
        test = test[test[time_col] > test_cutoff]

    # Проверки (только если сплит не пустой)
    if not val.empty:
        assert train[time_col].max() < val[time_col].min(), "Leakage: train and val overlap"
    if not test.empty and not val.empty:
        assert val[time_col].max() < test[time_col].min(), "Leakage: val and test overlap"

    return TemporalSplit(train=train, val=val, test=test)