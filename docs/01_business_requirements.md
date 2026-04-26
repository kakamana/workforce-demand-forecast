# Business Requirements — Workforce Demand Forecasting

## 1. Problem Statement
Workforce-planning teams need 6 to 12-month forward visibility on **openings demand** at the sector level so that recruitment, training-pipeline, and contractor-vendor capacity can be sized in advance. Current practice — a quarterly headcount review — lags the demand signal by 3 to 6 months. Job-posting volume is a real-time leading indicator; we use it.

## 2. Stakeholders
| Role | Interest | Success criterion |
|------|----------|-------------------|
| Workforce planning | Forward openings forecast | < 10% MAPE at 1-month, < 25% at 12-month |
| Talent acquisition | Sourcing pipeline sizing | Per-sector forecast feed to ATS |
| L&D | Training pipeline | Forecast feeds course planning 6 months ahead |
| Vendor management | Contractor capacity | Quarterly bridge from forecast → vendor SoWs |
| Finance | Headcount cost model | Quarterly forecast feeds the annual plan |

## 3. Business Objectives
1. **Per-sector openings forecast** with 95% prediction interval.
2. **Backtested rolling-origin** evaluation, not single-fold CV.
3. **Posting-volume → openings** model that quantifies the lead-time of postings as a signal.
4. Forecast updated **monthly** (or weekly with intra-month nowcast).

## 4. KPIs
| KPI | Definition | Target | Baseline |
|-----|-----------|--------|----------|
| 1-month MAPE (sector) | mean |actual − forecast| / actual | ≤ 10% | 18% (naïve) |
| 6-month MAPE (sector) | – | ≤ 18% | 32% |
| 12-month MAPE (sector) | – | ≤ 25% | 48% |
| 95% PI coverage | % of actuals inside the 95% interval | ≥ 90% | – |
| Time from data → forecast | ETL + train + serve | < 30 minutes | – |

## 5. Scope
**In scope:** 20 sectors with monthly cadence; openings, hires, separations, postings, unemployment-rate features; horizon up to 12 months.
**Out of scope:** sub-sector / role-level forecasts; intra-day signals; salary forecasting (separate project).

## 6. Constraints & Assumptions
- **Data refresh:** monthly batch; signal horizon limited by data freshness.
- **Compute:** CPU only; LightGBM + ETS easily fit each sector under 10 seconds.
- **Explainability:** SHAP on LightGBM for the global feature-importance story; ETS coefficients reported per sector.

## 7. Risks
| Risk | Likelihood | Impact | Mitigation |
|------|-----------|--------|------------|
| Posting-volume noise (data-vendor scrape gaps) | High | Medium | Robust median-smoothed lag features |
| Regime change (post-COVID style structural break) | Medium | High | Rolling-origin backtest; widen PIs in turbulent periods |
| Sector mis-classification at the data-vendor level | Medium | Medium | Manual remap layer in `data.py` |
| Over-fitting to seasonal pattern | Medium | Medium | Hold-out a full 12 months; report in CI |

## 8. Timeline
- **Week 1** — Synthetic panel + naïve baselines
- **Week 2** — LightGBM with lag features + ETS per sector
- **Week 3** — Rolling-origin backtest + PI calibration
- **Week 4** — FastAPI + Next.js per-sector UI
- **Week 5** — Hierarchical reconciliation + content; ship
