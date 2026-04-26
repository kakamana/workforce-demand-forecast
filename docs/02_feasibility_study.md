# Feasibility Study — Workforce Demand Forecasting

## 1. Data feasibility

### Synthetic panel
- **Generator:** `src/demand_forecast/data.py::make_panel()` — 60 months × 20 sectors with `month, sector, openings, hires, separations, postings_count, unemployment_rate`.
- **Why synthetic:** real JOLTS publishes at industry level; sector-level scraped postings are vendor-restricted. Synthetic mirrors the schema and dynamics for an open, reproducible portfolio.
- **Demonstration:** trend + sector-specific seasonal cycle + a leading-indicator relationship between postings and openings is injected.

### Real-world equivalent
- **JOLTS** (BLS) — monthly hires / openings / separations at industry level.
- **Job-posting vendor** (Lightcast, LinkUp, Indeed Hiring Lab) — monthly posting counts per sector / occupation.
- **Unemployment rate** (BLS LAUS, UAE FCSA) — macro covariate.

## 2. Technical feasibility
- **Algorithmic shortlist**
  - LightGBM regression with lag features (1, 3, 6, 12 months) — main
  - ETS (statsmodels) per sector — series-level baseline
  - Sklearn `LinearRegression` fallback if LightGBM/statsmodels unavailable
- **Compute:** 1 CPU; per-sector ETS fits in ~1 second; LightGBM on the full panel under 30 seconds.
- **Serving:** FastAPI + LightGBM pickle (~1–5 MB) + per-sector ETS pickles (small).

## 3. Economic feasibility
| Line item | Monthly cost |
|-----------|--------------|
| 1× small container | ~$8 |
| Storage | ~$1 |
| Job-postings data feed (real deployment) | $500 – $5,000 |
| **Total (synthetic dev)** | **~$9 / mo** |

**Value:** a 6-month forward openings forecast that is even 10pt better than the naïve baseline saves recruitment + contractor scrambling cost across the year. For a 5,000-FTE org, the return-on-spend dwarfs the data-feed cost.

## 4. Operational feasibility
- **Refresh cadence:** monthly batch; weekly nowcast as stretch.
- **Monitoring:** rolling-origin MAPE; PI coverage; PSI on top features.
- **Human-in-the-loop:** workforce planner overrides for known one-off events (M&A, regulatory changes).

## 5. Ethical / legal feasibility
- **No PII** in any layer of the pipeline.
- **Job-posting vendor licensing** must be respected in real deployments.
- **Forecast uncertainty surfaced** explicitly (PIs in UI), not hidden behind a single number.

## 6. Recommendation
**Go.** Method is well-understood, infra is trivial, and a sector-level openings forecast directly maps to recruitment / training / vendor planning decisions that today rely on lagging data.
