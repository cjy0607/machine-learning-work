"""Data loading, cleaning, feature engineering and split helpers."""
from __future__ import annotations

import numpy as np
import pandas as pd

ARFF_PATH = "data/creditcard.arff"
RAW_COLUMNS = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount", "Class"]
V_FEATURES = [f"V{i}" for i in range(1, 29)]


def load_raw(arff_path: str = ARFF_PATH) -> pd.DataFrame:
    """Load the OpenML creditcard ARFF file (33 header lines)."""
    df = pd.read_csv(arff_path, skiprows=33, header=None, names=RAW_COLUMNS)
    df["Class"] = df["Class"].astype(str).str.strip("'").astype(int)
    return df


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["log_amount"] = np.log1p(df["Amount"].astype(float))
    # Time is seconds since the first transaction.  We do NOT use absolute Time
    # as a feature (it would be a deployment-time leakage); only its position
    # within a 24h cycle is kept, and its meaning is discussed in the report.
    df["hour"] = (df["Time"].astype(float) // 3600) % 24
    df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24.0)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24.0)
    return df


def clean_data(df: pd.DataFrame, drop_duplicates: bool = True) -> pd.DataFrame:
    if drop_duplicates:
        df = df.drop_duplicates()
    df = df.reset_index(drop=True)
    return add_features(df)


def feature_columns(feature_set: str = "full") -> list[str]:
    if feature_set == "v":
        return list(V_FEATURES)
    if feature_set == "v_amount":
        return list(V_FEATURES) + ["log_amount"]
    if feature_set == "full":
        return list(V_FEATURES) + ["log_amount", "hour_sin", "hour_cos"]
    raise ValueError(f"unknown feature set: {feature_set}")


def make_xy(df: pd.DataFrame, feature_set: str = "full"):
    cols = feature_columns(feature_set)
    X = df[cols].to_numpy(dtype=np.float32)
    y = df["Class"].to_numpy(dtype=np.int8)
    return X, y, cols


def temporal_masks(df: pd.DataFrame):
    """Train < 24h, validation 24-32h, test >= 32h (relative to first transaction)."""
    train = df["Time"] < 24 * 3600
    val = (df["Time"] >= 24 * 3600) & (df["Time"] < 32 * 3600)
    test = df["Time"] >= 32 * 3600
    return train.to_numpy(), val.to_numpy(), test.to_numpy()
