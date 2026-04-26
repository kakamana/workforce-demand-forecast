# Model Card — Workforce Demand Forecast

## Intended use
Decision-aid for workforce-planning teams: forward openings forecast at sector level for horizons 1–12 months, with 95% prediction intervals. Inputs the recruitment-pipeline and vendor-capacity sizing process.

## Method
- LightGBM regression on lag features (`open_lag_{1,3,6,12}`, `roll_mean_{3,6,12}`, postings + unemployment lags, calendar, sector dummies).
- Quantile LightGBMs at α ∈ {0.025, 0.5, 0.975} for the PI.
- Per-sector ETS (Holt-Winters additive) as series-level baseline + PI from in-sample residual sigma.
- Ensemble: `w·LGBM + (1−w)·ETS` with default `w=0.6`.
- Fallbacks: `LinearRegression` if LightGBM missing; seasonal-naive if statsmodels missing.

## Training data
Synthetic 60-month × 20-sector panel (see `data/data_card.md`).

## Metrics
| Metric | Target |
|--------|--------|
| 1-month MAPE (sector) | ≤ 10% |
| 6-month MAPE (sector) | ≤ 18% |
| 12-month MAPE (sector) | ≤ 25% |
| 95% PI coverage | ≥ 90% |

## Limitations
- Synthetic data lacks real macro shocks (e.g. COVID).
- Postings-vendor licensing is required for production.
- Fixed ensemble weight; per-sector weights are an obvious extension.

## Ethical considerations
- No PII in any layer.
- `decision_aid_disclaimer` in every API response.
- Forecast uncertainty surfaced explicitly (PI band) — never a single number alone.

## Retraining
- Monthly batch retrain.
- Trigger: rolling 6-month MAPE > 1.5× baseline.

## Ownership
- On-call DS: Asad
- Runbook: `mlops/runbook.md`
