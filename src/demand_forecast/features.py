"""Lag-feature engineering for the demand-forecast LightGBM model."""
from __future__ import annotations

import numpy as np
import pandas as pd

LAGS_OPENINGS = (1, 3, 6, 12)
ROLLING_OPENINGS = (3, 6, 12)
LAGS_POSTINGS = (0, 1, 3)
LAGS_UNEMP = (0, 1)


def build_lag_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add lag / rolling / calendar features per sector.

    Expects columns: month, sector, openings, postings_count, unemployment_rate.
    """
    out_parts = []
    for sector, sub in df.sort_values("month").groupby("sector"):
        sub = sub.copy()
        for L in LAGS_OPENINGS:
            sub[f"open_lag_{L}"] = sub["openings"].shift(L)
        for W in ROLLING_OPENINGS:
            sub[f"open_roll_{W}"] = sub["openings"].shift(1).rolling(W).mean()
        for L in LAGS_POSTINGS:
            sub[f"post_lag_{L}"] = sub["postings_count"].shift(L)
        for L in LAGS_UNEMP:
            sub[f"unemp_lag_{L}"] = sub["unemployment_rate"].shift(L)

        m = sub["month"].dt.month
        sub["month_sin"] = np.sin(2.0 * np.pi * m / 12.0)
        sub["month_cos"] = np.cos(2.0 * np.pi * m / 12.0)
        sub["year_idx"] = sub["month"].dt.year - sub["month"].dt.year.min()
        out_parts.append(sub)

    out = pd.concat(out_parts, axis=0).sort_values(["sector", "month"]).reset_index(drop=True)
    sec_dummies = pd.get_dummies(out["sector"], prefix="sec", drop_first=True)
    out = pd.concat([out, sec_dummies.astype(float)], axis=1)
    return out


def feature_columns(df: pd.DataFrame) -> list[str]:
    drop = {"month", "sector", "openings", "hires", "separations",
            "postings_count", "unemployment_rate"}
    return [c for c in df.columns if c not in drop]
