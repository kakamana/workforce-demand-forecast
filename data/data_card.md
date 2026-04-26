# Data Card — H19 Workforce Demand Forecasting

## Dataset composition

| Layer | Source | Rows × cols | Purpose |
|-------|--------|-------------|---------|
| Synthetic monthly panel | `src/demand_forecast/data.py::make_panel()` | 60 × 20 = 1,200 × 7 | Reproducible sector × month panel |

## Fields

| Field | Type | Description |
|---|---|---|
| `month` | date (YYYY-MM-01) | First-of-month timestamp |
| `sector` | str | one of 20 sectors |
| `openings` | int | sector's job openings that month |
| `hires` | int | hires that month |
| `separations` | int | separations that month |
| `postings_count` | int | scraped public postings (leading indicator) |
| `unemployment_rate` | float | macro covariate (%) |

## Generative process
- Sector base level drawn from a log-normal with sector-specific scale.
- Trend: `1 + 0.005 × month_idx` plus per-sector multiplicative drift.
- Seasonality: 12-month cycle with sector-specific phase + amplitude.
- Postings lead openings by 1–3 months with multiplicative noise.
- Unemployment rate AR(1) with mean reversion.

## Known biases
- Synthetic only — real macro shocks (e.g. COVID) are not represented.
- Postings → openings relationship is fixed; in reality the lead-time varies by sector.

## PII
None.

## Splits
None — backtest uses **rolling-origin evaluation** instead of a fixed split.

## Reproducing
```bash
python -m demand_forecast.data
```
Deterministic seed = 42. Output written to `data/processed/panel.parquet`.

## Licensing
- MIT (this repo).
