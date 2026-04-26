# Notebook 03 — Modeling

## 1. Naïve baselines
- `last_value` and `seasonal_naive (lag-12)`. Log MAPE per horizon.

## 2. ETS per sector
>>> `from demand_forecast.models import fit_ets_per_sector`
>>> `ets_models = fit_ets_per_sector(df)` — AIC selects A vs M components.

## 3. LightGBM with lag features
>>> `from demand_forecast.models import train_lgbm_demand`
>>> `lgbm = train_lgbm_demand(df_features)` — quantile models for 95% PI.

## 4. Ensemble
>>> `from demand_forecast.models import blend`
>>> `blend(ets_pred, lgbm_pred, w=0.6)`

## 5. Backtest
>>> `from demand_forecast.models import rolling_origin_backtest`
>>> `report = rolling_origin_backtest(df, horizons=[1, 3, 6, 12])`

## 6. Persist
>>> `models.save(lgbm, "lgbm_demand.pkl")`
>>> `for s, m in ets_models.items(): models.save(m, f"ets_{s}.pkl")`
