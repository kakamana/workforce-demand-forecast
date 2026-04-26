"""Inference wrapper for the workforce-demand forecaster."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import pandas as pd

from . import models
from .data import PROCESSED, make_panel

PARQUET = PROCESSED / "panel.parquet"


def _load_panel() -> pd.DataFrame:
    if PARQUET.exists():
        return pd.read_parquet(PARQUET)
    return make_panel()


@lru_cache(maxsize=1)
def _artifacts():
    df = _load_panel()
    feats = models.build_lag_features(df)
    lgbm = models.train_lgbm_demand(feats)
    ets = models.fit_ets_per_sector(df)
    return df, lgbm, ets


def forecast(sector: str, horizon: int = 12) -> dict:
    df, lgbm, ets = _artifacts()
    if sector not in df["sector"].unique():
        raise ValueError(f"unknown sector: {sector}")
    out = models.forecast_sector(df, sector, horizon=horizon,
                                 lgbm=lgbm, ets_models=ets)
    out["history"] = out["history"][-24:]   # only return the last 24 months for the UI
    return out
