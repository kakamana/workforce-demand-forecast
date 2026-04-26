# Data Sources — H19 Workforce Demand Forecasting

## Primary

| # | Source | URL | Fields used | License |
|---|--------|-----|-------------|---------|
| 1 | Synthetic monthly panel (`src/demand_forecast/data.py`) | n/a | All 7 fields (see `data_card.md`) | MIT |

## Real-world equivalents

| Source | URL | Use |
|--------|-----|-----|
| BLS JOLTS | https://www.bls.gov/jlt/ | Hires / openings / separations at industry level |
| BLS LAUS | https://www.bls.gov/lau/ | State / metro unemployment rate |
| UAE FCSA Labour Force Survey | https://fcsc.gov.ae/ | UAE-specific monthly labour-market data |
| Lightcast (formerly Burning Glass) | https://lightcast.io/ | Job-postings vendor (sector / occupation) |
| LinkUp | https://linkup.com/ | Job-postings vendor (verified employer feeds) |
| Indeed Hiring Lab | https://www.hiringlab.org/ | Public-good monthly posting indices |

## Synthetic generation
`src/demand_forecast/data.py::make_panel(seed=42)` writes
`data/processed/panel.parquet`. Deterministic — no individual records.

## How to regenerate
```bash
python -m demand_forecast.data
```

## Attribution
This project uses no third-party datasets. The methodology references
Hyndman & Athanasopoulos (FPP3) and Ke et al. (LightGBM) — see `docs/03_methodology.md`.
