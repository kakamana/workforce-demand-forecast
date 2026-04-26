# Notebook 02 — Feature Engineering

>>> `from demand_forecast.features import build_lag_features`

## 1. Lag set
`lag_1, lag_3, lag_6, lag_12` of `openings`; `roll_mean_{3,6,12}`.

## 2. Postings lags
`postings_lag_0, postings_lag_1, postings_lag_3`.

## 3. Macro
`unemployment_lag_0, unemployment_lag_1`.

## 4. Calendar
`month_sin = sin(2π · m / 12)`, `month_cos = cos(2π · m / 12)`, `year_idx`.

## 5. Sector
One-hot dummies (drop-first).

## 6. Sanity checks
- Drop rows with any NaN (the first 12 months per sector).
- Confirm shape `(n_remaining, k_features)` matches expectations.
