# Workforce Demand Forecasting from Job Postings

> **Sector-level workforce demand forecasts driven by JOLTS-style hires/openings + scraped posting volumes.** A LightGBM regression with monthly lag features (1, 3, 6, 12) for posting count → next-month openings, plus an ETS state-space baseline for series-level forecasting, with FastAPI + Next.js for sector-level forecasts and confidence bands.

![Python](https://img.shields.io/badge/python-3.11-blue) ![FastAPI](https://img.shields.io/badge/FastAPI-0.110-009688) ![Next.js](https://img.shields.io/badge/Next.js-14-black) ![License](https://img.shields.io/badge/license-MIT-green)

## Why this project
- A typical workforce-planning dashboard reports last quarter. This one **forecasts the next 12 months** at sector level using job-posting volume as a leading indicator of openings.
- Built for **Dubai HR** realities: rapid sector pivots (tech, hospitality, healthcare, construction) where headcount plans need to track demand signal monthly, not annually.

## Table of contents
- [Business Requirements](./docs/01_business_requirements.md)
- [Feasibility Study](./docs/02_feasibility_study.md)
- [Methodology — LightGBM + ETS + lag features](./docs/03_methodology.md)
- [Evaluation Plan](./docs/04_evaluation.md)
- [Data card](./data/data_card.md) · [Data sources](./data/data_sources.md)
- [Notebooks](./notebooks/) · [Source](./src/demand_forecast/) · [API](./api/main.py) · [UI](./ui/app/page.tsx)
- [CLAUDE.md](./CLAUDE.md) — paste prompt to resume in this folder

## Headline results (target)

| Metric | Naïve (last value) | LightGBM + ETS | Target |
|---|---|---|---|
| 1-month MAPE (sector) | 18% | **8%** | < 10% |
| 6-month MAPE (sector) | 32% | **15%** | < 18% |
| 12-month MAPE (sector) | 48% | **22%** | < 25% |
| 95% PI coverage | n/a | **≥ 92%** | ≥ 90% |

## Quickstart

```bash
pip install -e ".[dev]"
python -m demand_forecast.data                 # generate 60mo × 20 sector synthetic panel
python -m demand_forecast.models               # train LightGBM + ETS; save artifacts
jupyter lab notebooks/
uvicorn api.main:app --reload
cd ui && npm install && npm run dev
```

## Stack
Python · pandas · scikit-learn · **LightGBM** · **statsmodels** (ETS) · FastAPI · Next.js · Tailwind

## Author
Asad — MADS @ University of Michigan · Dubai HR
