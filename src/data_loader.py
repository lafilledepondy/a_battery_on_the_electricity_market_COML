from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import torch


@dataclass(frozen=True) # frozen=True <=> read-only after creation 
class LPmodelData:
    T: int
    S: float
    R: float
    s0: float
    pi: list[float]

    def to_lp_kwargs(self) -> dict: # same as getAttr() but returns all the key args for the LP !!! solve_lp(**data.to_lp_kwargs()) instead of solve_lp(data.T, data.S, data.R, data.s0, data.pi)
        return {
            "T": self.T,
            "S": self.S,
            "R": self.R,
            "s0": self.s0,
            "pi": self.pi,
        }


def _parse_var_line(line: str) -> float:
    value_part = line.split("#", 1)[0].strip() #ignores comments defined after #
    if "=" in value_part:
        value_part = value_part.split("=", 1)[1].strip() #if = is present=> take the part after it
    return float(value_part)


def load_battery_params(param_path: str | Path) -> tuple[float, float]:
    """Load battery capacity S and max charge/discharge rate R from parameters.txt."""
    with open(param_path, encoding="utf-8") as f:
        lines = f.readlines()

    if len(lines) < 2:
        raise ValueError("parameters.txt must contain at least 2 lines (S and R).")

    S = _parse_var_line(lines[0])
    R = _parse_var_line(lines[1])
    return S, R


def load_LP_data(
    csv_path: str | Path,
    param_path: str | Path,
    s0: float,
    date: Optional[int] = None,
) -> LPmodelData:
    S, R = load_battery_params(param_path)

    df = pd.read_csv(csv_path)

    if date is not None:
        if "date" not in df.columns:
            raise ValueError("Cannot filter by date: 'date' column not found in CSV.")
        df = df[df["date"] == date]

    if df.empty:
        raise ValueError("No rows available after loading/filtering the CSV.")

    pi = df["pi"].astype(float).tolist()
    return LPmodelData(T=df.shape[0], S=S, R=R, s0=s0, pi=pi)


@dataclass(frozen=True)
class MLData:
    X: pd.DataFrame
    y: pd.Series
    feature_names: list[str]


def load_ml_data(
    csv_path: str | Path,
    target_col: str = "pi",
    feature_cols: Optional[list[str]] = None,
    date: Optional[int] = None,
) -> MLData:
    df = pd.read_csv(csv_path)

    if date is not None:
        if "date" not in df.columns:
            raise ValueError("Cannot filter by date: 'date' column not found in CSV.")
        df = df[df["date"] == date]

    if df.empty:
        raise ValueError("No rows available after loading/filtering the CSV.")

    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found in CSV.")

    if feature_cols is None:
        features = [col for col in df.columns if col != target_col]
    else:
        missing = [col for col in feature_cols if col not in df.columns]
        if missing:
            raise ValueError(f"Feature columns not found in CSV: {missing}")
        features = list(feature_cols)

    X = df[features].copy()
    y = df[target_col].astype(float).copy()
    return MLData(X=X, y=y, feature_names=features)


@dataclass(frozen=True)
class DailyDataset:
    """24 lines, hours of the main dataset"""
    features: torch.Tensor  # (n_days, T, input_dim)
    costs: torch.Tensor     # (n_days, T), minimization convention (-pi)
    prices: torch.Tensor    # (n_days, T), true electricity prices pi
    feature_names: list[str]
    dates: list[int]


def _encode_hourly_features(df: pd.DataFrame, feature_cols: list[str]) -> tuple[np.ndarray, list[str]]:
    """Encoding: hour (cyclical); season/weather (categorical)"""
    encoded_cols: list[np.ndarray] = []
    names: list[str] = []

    for col in feature_cols:
        if col == "heure":
            vals = df[col].to_numpy(dtype=np.float32)
            angles = 2.0 * np.pi * vals / 24.0
            encoded_cols.extend([np.sin(angles), np.cos(angles)])
            names.extend(["heure_sin", "heure_cos"])
        elif col == "saison":
            vals = df[col].astype(str).str.strip().str.lower().to_numpy()
            for s in ("hiver", "printemps", "ete", "automne"):
                encoded_cols.append((vals == s).astype(np.float32))
                names.append(f"saison_{s}")
        elif col == "meteo":
            vals = df[col].astype(str).str.strip().str.lower().to_numpy()
            for m in ("soleil", "nuageux", "pluie", "orage", "tempete"):
                encoded_cols.append((vals == m).astype(np.float32))
                names.append(f"meteo_{m}")
        else:
            encoded_cols.append(df[col].to_numpy(dtype=np.float32))
            names.append(col)

    return np.column_stack(encoded_cols), names


def load_daily_data(
    csv_path: str | Path,
    target_col: str = "pi",
    encode_features: bool = True,
) -> DailyDataset:
    """Load CSV and group rows by `date` into `(n_days, T, input_dim)` tensors."""
    df = pd.read_csv(csv_path)
    if df.empty:
        raise ValueError("No rows available in CSV.")
    if "date" not in df.columns:
        raise ValueError("Cannot group by day: 'date' column not found in CSV.")
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found in CSV.")

    sort_cols = ["date", "heure"] if "heure" in df.columns else ["date"]
    df = df.sort_values(sort_cols).reset_index(drop=True)

    feature_cols = [c for c in df.columns if c not in ("date", target_col)]
    if encode_features:
        X_arr, feature_names = _encode_hourly_features(df, feature_cols)
    else:
        X_arr = df[feature_cols].to_numpy(dtype=np.float32)
        feature_names = feature_cols

    pi_arr = df[target_col].to_numpy(dtype=np.float32)
    dates_series = df["date"].to_numpy()

    unique_dates = [int(d) for d in pd.unique(dates_series)]
    day_X, day_pi = [], []
    expected_T: Optional[int] = None

    for d in unique_dates:
        mask = dates_series == d
        if expected_T is None:
            expected_T = int(mask.sum())
        elif int(mask.sum()) != expected_T:
            raise ValueError(f"Day {d} has {int(mask.sum())} rows, expected {expected_T}.")
        day_X.append(X_arr[mask])
        day_pi.append(pi_arr[mask])

    features = torch.from_numpy(np.stack(day_X, axis=0))
    prices = torch.from_numpy(np.stack(day_pi, axis=0))
    return DailyDataset(
        features=features,
        costs=-prices,
        prices=prices,
        feature_names=feature_names,
        dates=unique_dates,
    )


def split_daily_data(
    dataset: DailyDataset,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    seed: int = 42,
    standardize: bool = True,
) -> tuple[DailyDataset, DailyDataset, DailyDataset]:
    """Shuffle days and split into (train, val, test) DailyDatasets."""
    n_days = dataset.features.shape[0]
    n_train = int(n_days * train_ratio)
    n_val = int(n_days * val_ratio)
    if n_train == 0 or n_val == 0 or (n_train + n_val) >= n_days:
        raise ValueError("Dataset too small for the requested train/val/test split.")

    perm = torch.randperm(n_days, generator=torch.Generator().manual_seed(seed))
    idx_train = perm[:n_train]
    idx_val = perm[n_train : n_train + n_val]
    idx_test = perm[n_train + n_val :]

    feats = dataset.features.clone()
    if standardize:
        train_feats_flat = feats[idx_train].reshape(-1, feats.shape[-1])
        mean = train_feats_flat.mean(dim=0)
        std = train_feats_flat.std(dim=0).clamp(min=1e-8)
        feats = (feats - mean) / std

    def _subset(idx: torch.Tensor) -> DailyDataset:
        return DailyDataset(
            features=feats[idx],
            costs=dataset.costs[idx],
            prices=dataset.prices[idx],
            feature_names=dataset.feature_names,
            dates=[dataset.dates[int(i)] for i in idx],
        )

    return _subset(idx_train), _subset(idx_val), _subset(idx_test)
