from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import pandas as pd


@dataclass(frozen=True) # frozen=True <=> read-only after creation 
class BatteryData_LPmodel:
    T: int
    S: float
    R: float
    s0: float
    pi: list[float]

    def to_lp_kwargs(self) -> dict: # same as getAttr() but returns all the key args for the LP
        return {
            "T": self.T,
            "S": self.S,
            "R": self.R,
            "s0": self.s0,
            "pi": self.pi,
        }


def load_battery_data(
    csv_path: str | Path,
    S: float,
    R: float,
    s0: float,
    date: Optional[int] = None,
) -> BatteryData_LPmodel:
    df = pd.read_csv(csv_path)

    if date is not None:
        if "date" not in df.columns:
            raise ValueError("Cannot filter by date: 'date' column not found in CSV.")
        df = df[df["date"] == date]

    if df.empty:
        raise ValueError("No rows available after loading/filtering the CSV.")

    pi = df["pi"].astype(float).tolist()
    return BatteryData_LPmodel(T=df.shape[0], S=S, R=R, s0=s0, pi=pi)
