# Notebook 01 — EDA: synthetic monthly panel

>>> `from demand_forecast.data import make_panel; df = make_panel()`

## 1. Coverage
- Months × sectors grid; verify no holes.
- Per-sector record count = 60.

## 2. Series shape
- Plot `openings` vs `month` per sector (small multiples).
- Trend / seasonality / level visual inspection.

## 3. Cross-correlation
- `postings_count` vs `openings`: cross-correlation at lags 0, 1, 2, 3, 6, 12.
- Identify the median lead-time across sectors.

## 4. Stationarity
- ADF + KPSS on each sector's openings series after first-differencing.

## 5. Macro covariate
- `unemployment_rate` distribution; correlation with openings (expected negative).

## 6. Hypotheses for modeling
1. `postings_count` leads `openings` by 1–3 months in most sectors.
2. The 12-month seasonal cycle is the dominant deterministic component.
3. Sector heterogeneity is large enough to justify per-sector ETS over a single global model.
