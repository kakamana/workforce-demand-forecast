"""Forecast models: LightGBM (with lag features) + ETS (per sector).

Both legs are optional — the module degrades gracefully:
- If `lightgbm` is missing → fall back to sklearn `LinearRegression`.
- If `statsmodels` is missing → ETS leg returns the seasonal-naïve baseline.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .data import make_panel
from .features import build_lag_features, feature_columns

MODEL_DIR = Path(__file__).resolve().parents[2] / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Optional imports
# ---------------------------------------------------------------------------
try:
    import lightgbm as lgb  # type: ignore
    HAS_LGBM = True
except ImportError:  # pragma: no cover
    HAS_LGBM = False

try:
    from statsmodels.tsa.holtwinters import ExponentialSmoothing  # type: ignore
    HAS_SM = True
except ImportError:  # pragma: no cover
    HAS_SM = False


# ---------------------------------------------------------------------------
# Cross-sectional model (LightGBM with quantile PIs, or LR fallback)
# ---------------------------------------------------------------------------
@dataclass
class CrossSectionalModel:
    feature_cols: list[str]
    median: object
    lower: object | None
    upper: object | None

    def predict(self, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        Xv = X[self.feature_cols].astype(float).values
        med = np.asarray(self.median.predict(Xv))
        if self.lower is not None and self.upper is not None:
            lo = np.asarray(self.lower.predict(Xv))
            hi = np.asarray(self.upper.predict(Xv))
        else:
            # Symmetric ±20% PI as a conservative fallback
            lo = med * 0.80
            hi = med * 1.20
        return med, lo, hi


def train_lgbm_demand(df_features: pd.DataFrame) -> CrossSectionalModel:
    """Fit median + 2.5/97.5 quantile LightGBMs (or LR fallback)."""
    df = df_features.dropna().reset_index(drop=True)
    feats = feature_columns(df)
    X = df[feats].astype(float).values
    y = df["openings"].astype(float).values

    if HAS_LGBM:
        common = dict(
            n_estimators=400, learning_rate=0.05, max_depth=-1,
            num_leaves=31, min_child_samples=10, subsample=0.85,
            colsample_bytree=0.85, verbose=-1,
        )
        m_med = lgb.LGBMRegressor(objective="regression", **common).fit(X, y)
        m_lo = lgb.LGBMRegressor(objective="quantile", alpha=0.025, **common).fit(X, y)
        m_hi = lgb.LGBMRegressor(objective="quantile", alpha=0.975, **common).fit(X, y)
        return CrossSectionalModel(feats, m_med, m_lo, m_hi)

    from sklearn.linear_model import LinearRegression
    lr = LinearRegression().fit(X, y)
    return CrossSectionalModel(feats, lr, None, None)


# ---------------------------------------------------------------------------
# Per-sector ETS
# ---------------------------------------------------------------------------
def fit_ets_per_sector(df: pd.DataFrame) -> dict:
    """Fit Holt-Winters ETS per sector. If statsmodels missing, return seasonal-naive."""
    out: dict = {}
    for sector, sub in df.sort_values("month").groupby("sector"):
        y = sub.set_index("month")["openings"].astype(float)
        if HAS_SM and len(y) >= 24:
            try:
                model = ExponentialSmoothing(
                    y, trend="add", seasonal="add", seasonal_periods=12,
                    initialization_method="estimated",
                ).fit(optimized=True)
                out[sector] = model
                continue
            except Exception:  # pragma: no cover
                pass
        out[sector] = ("seasonal_naive", y)
    return out


def ets_forecast(model_obj, horizon: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Forecast median + 95% PI for a fitted ETS model (or seasonal-naïve fallback)."""
    if isinstance(model_obj, tuple) and model_obj[0] == "seasonal_naive":
        y = model_obj[1]
        last12 = y.iloc[-12:].values
        # Repeat the last 12-month pattern
        med = np.tile(last12, int(np.ceil(horizon / 12)))[:horizon]
        # Width = 1.5 * std of last 24
        sigma = float(y.iloc[-24:].std())
        lo = med - 1.96 * sigma
        hi = med + 1.96 * sigma
        return med, lo, hi
    fc = model_obj.forecast(horizon)
    med = np.asarray(fc.values, dtype=float)
    # PI from in-sample residual std
    resid = np.asarray(model_obj.resid, dtype=float)
    sigma = float(np.nanstd(resid))
    lo = med - 1.96 * sigma
    hi = med + 1.96 * sigma
    return med, lo, hi


# ---------------------------------------------------------------------------
# Blend + recursive sector forecast
# ---------------------------------------------------------------------------
def blend(a: np.ndarray, b: np.ndarray, w: float = 0.6) -> np.ndarray:
    return w * np.asarray(a) + (1.0 - w) * np.asarray(b)


def forecast_sector(
    df: pd.DataFrame,
    sector: str,
    horizon: int = 12,
    lgbm: CrossSectionalModel | None = None,
    ets_models: dict | None = None,
) -> dict:
    """Return history + forecast + 95% PI for a given sector."""
    sub = df[df["sector"] == sector].sort_values("month").copy()
    if sub.empty:
        raise ValueError(f"unknown sector: {sector}")

    if ets_models is None:
        ets_models = fit_ets_per_sector(df)
    if lgbm is None:
        lgbm = train_lgbm_demand(build_lag_features(df))

    ets_med, ets_lo, ets_hi = ets_forecast(ets_models[sector], horizon)

    # LightGBM recursive: append synthetic future rows then predict
    last_month = sub["month"].max()
    future_months = pd.date_range(last_month + pd.offsets.MonthBegin(1),
                                  periods=horizon, freq="MS")
    growth = float(sub["postings_count"].pct_change().tail(6).mean() or 0.0)
    last_post = float(sub["postings_count"].iloc[-1])
    last_unemp = float(sub["unemployment_rate"].iloc[-1])

    work = sub.copy()
    lgbm_med = np.zeros(horizon)
    lgbm_lo = np.zeros(horizon)
    lgbm_hi = np.zeros(horizon)
    for h, m in enumerate(future_months):
        proj_post = max(1.0, last_post * (1.0 + growth) ** (h + 1))
        new_row = dict(
            month=m, sector=sector,
            openings=np.nan,
            hires=np.nan, separations=np.nan,
            postings_count=proj_post,
            unemployment_rate=last_unemp,
        )
        work = pd.concat([work, pd.DataFrame([new_row])], ignore_index=True)
        feats = build_lag_features(work[work["sector"] == sector])
        feat_row = feats.iloc[[-1]]
        med, lo, hi = lgbm.predict(feat_row)
        lgbm_med[h] = float(med[0])
        lgbm_lo[h] = float(lo[0])
        lgbm_hi[h] = float(hi[0])
        work.loc[work.index[-1], "openings"] = float(med[0])

    med = blend(lgbm_med, ets_med, w=0.6)
    lo = np.minimum(lgbm_lo, ets_lo)
    hi = np.maximum(lgbm_hi, ets_hi)

    return dict(
        sector=sector,
        history=[
            dict(month=str(r["month"].date()), openings=int(r["openings"]))
            for _, r in sub.iterrows()
        ],
        forecast=[
            dict(month=str(future_months[i].date()),
                 yhat=float(round(med[i], 2)),
                 lower=float(round(lo[i], 2)),
                 upper=float(round(hi[i], 2)))
            for i in range(horizon)
        ],
    )


# ---------------------------------------------------------------------------
# Backtest
# ---------------------------------------------------------------------------
def rolling_origin_backtest(
    df: pd.DataFrame,
    horizons: tuple[int, ...] = (1, 3, 6, 12),
    cutoffs: tuple[int, ...] = (36, 42, 48),
) -> pd.DataFrame:
    rows = []
    for cut in cutoffs:
        train_max_month = df["month"].drop_duplicates().sort_values().iloc[cut - 1]
        train = df[df["month"] <= train_max_month]
        test = df[df["month"] > train_max_month]
        ets_models = fit_ets_per_sector(train)
        lgbm = train_lgbm_demand(build_lag_features(train))
        for sector in df["sector"].unique():
            actuals = test[test["sector"] == sector].sort_values("month")["openings"].values
            if len(actuals) == 0:
                continue
            res = forecast_sector(train, sector, horizon=int(max(horizons)),
                                  lgbm=lgbm, ets_models=ets_models)
            yhat = np.array([r["yhat"] for r in res["forecast"]])
            for h in horizons:
                if len(actuals) >= h and len(yhat) >= h:
                    a = actuals[:h]; p = yhat[:h]
                    mape = float(np.mean(np.abs(a - p) / np.maximum(a, 1.0)))
                    rows.append(dict(cutoff=cut, sector=sector, horizon=h, mape=mape))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------
def save(obj, name: str) -> Path:
    path = MODEL_DIR / name
    joblib.dump(obj, path)
    return path


def load(name: str):
    return joblib.load(MODEL_DIR / name)


def fit_and_save(df: pd.DataFrame | None = None) -> dict:
    df = df if df is not None else make_panel()
    feats = build_lag_features(df)
    lgbm = train_lgbm_demand(feats)
    ets_models = fit_ets_per_sector(df)
    save(lgbm, "lgbm_demand.pkl")
    save(ets_models, "ets_models.pkl")
    return dict(
        n_rows=int(len(df)),
        n_sectors=int(df["sector"].nunique()),
        lgbm_features=lgbm.feature_cols,
        ets_method="statsmodels" if HAS_SM else "seasonal_naive",
        regressor="lightgbm" if HAS_LGBM else "linear_regression",
    )


if __name__ == "__main__":
    import json
    out = fit_and_save()
    print(json.dumps(out, indent=2))
