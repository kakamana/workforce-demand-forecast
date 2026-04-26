# Evaluation Plan — Workforce Demand Forecasting

## 1. Rolling-origin backtest
For each horizon `h ∈ {1, 3, 6, 12}`, walk the 60-month panel forward in 3-month steps. Report per-sector MAPE and PI coverage; aggregate to overall.

## 2. Primary scorecard

| Model | h=1 MAPE | h=3 MAPE | h=6 MAPE | h=12 MAPE | 95% PI cov |
|-------|----------|----------|----------|-----------|------------|
| Naïve (last value) | – | – | – | – | n/a |
| Seasonal naïve (lag-12) | – | – | – | – | n/a |
| ETS per sector | – | – | – | – | – |
| LightGBM (lag features) | – | – | – | – | – |
| **Ensemble (w=0.6)** | – | – | – | – | – |

## 3. PI calibration
- Reliability of the 95% interval: empirical coverage vs nominal across cut-offs.
- Sharpness (mean PI width / mean forecast).

## 4. Slice analysis
- Per-sector MAPE — flag the 3 worst.
- High-volatility vs low-volatility sectors (CV > 30%).
- Recent vs historical cut-offs (regime-change check).

## 5. Robustness
- Drop the `postings_count` covariate → measure MAPE decay (quantifies the leading-indicator value).
- Inject 10% missing months in `postings_count` → MAPE decay.
- Mid-panel structural break (multiplier shock) → PI coverage during shock.

## 6. Business impact
- Recruitment-pipeline sizing: forecasted openings × time-to-fill → required pipeline.
- Vendor capacity: forecasted gap × hourly cost → quarterly SoW envelope.
- L&D pipeline: top-3 sectors by forecast growth → next-quarter course planning.

## 7. Deployment readiness checklist
- [ ] Backtest table populated end-to-end
- [ ] PI coverage ≥ 90% at the 95% nominal level
- [ ] Per-sector forecast in `/forecast/{sector}` returns history + forecast + PI
- [ ] `mlops/model_card.md` updated
- [ ] UI shows confidence band + tooltip with horizon MAPE
