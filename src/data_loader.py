from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import pandas as pd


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


def load_LP_data(
    csv_path: str | Path,
    param_path: str | Path,
    s0: float,
    date: Optional[int] = None,
) -> LPmodelData:
    with open(param_path, encoding="utf-8") as f:
        lines = f.readlines()

    if len(lines) < 2:
        raise ValueError("parameters.txt must contain at least 2 lines (S and R).")

    S = _parse_var_line(lines[0])
    R = _parse_var_line(lines[1])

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
