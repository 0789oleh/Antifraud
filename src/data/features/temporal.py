"""Temporal features from TransactionDT.

TransactionDT — seconds since the start (86400 = 1 day).
Need: hour, day_of_week, is_night.
"""
import numpy as np
import pandas as pd


def add_temporal_features(
    df: pd.DataFrame,
    time_col: str = "TransactionDT",
    start_offset: int = 86400,
) -> pd.DataFrame:
    """
    Add hour, day_of_week, is_night.

    Args:
        df: dataframe with time_col
        time_col: column with time (seconds)
        start_offset: offset (first day = 86400)
    """
    seconds = df[time_col] - start_offset
    seconds = seconds.clip(lower=0)

    df = df.copy()
    df["hour"] = ((seconds % 86400) // 3600).astype("int8")
    df["day_of_week"] = ((seconds // 86400) % 7).astype("int8")
    df["is_night"] = (df["hour"] < 6).astype("int8")

    return df
