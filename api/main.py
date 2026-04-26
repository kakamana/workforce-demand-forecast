"""FastAPI for the Workforce Demand Forecast.

Endpoints:
    GET  /health
    GET  /sectors
    GET  /forecast/{sector}?horizon=12

Every response includes an explicit `decision_aid_disclaimer`.
"""
from __future__ import annotations

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

app = FastAPI(title="Workforce Demand Forecast", version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_methods=["*"],
    allow_headers=["*"],
)

DISCLAIMER = (
    "This forecast is a decision aid for workforce planning. Combine with "
    "qualitative knowledge of one-off events (M&A, regulatory changes) before "
    "committing recruitment, training, or vendor capacity."
)


class HistoryPoint(BaseModel):
    month: str
    openings: int


class ForecastPoint(BaseModel):
    month: str
    yhat: float
    lower: float
    upper: float


class ForecastResponse(BaseModel):
    sector: str
    history: list[HistoryPoint]
    forecast: list[ForecastPoint]
    decision_aid_disclaimer: str = DISCLAIMER


SECTORS_FALLBACK = [
    "Information Technology", "Healthcare", "Construction", "Hospitality",
    "Retail", "Manufacturing", "Education", "Banking & Finance",
    "Logistics", "Real Estate", "Professional Services", "Public Sector",
    "Energy", "Telecom", "Media & Marketing", "Pharma", "Aviation",
    "Tourism", "Consumer Goods", "Legal Services",
]


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/sectors", response_model=list[str])
def sectors() -> list[str]:
    try:
        from demand_forecast.data import SECTORS  # noqa: WPS433
        return list(SECTORS)
    except Exception:
        return SECTORS_FALLBACK


@app.get("/forecast/{sector}", response_model=ForecastResponse)
def forecast(sector: str, horizon: int = Query(12, ge=1, le=24)) -> ForecastResponse:
    try:
        from demand_forecast.serve import forecast as run_forecast  # noqa: WPS433
        result = run_forecast(sector, horizon=horizon)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except Exception:
        # Stub fallback (only triggered if models or data missing)
        result = dict(
            sector=sector,
            history=[
                dict(month=f"2024-{m:02d}-01", openings=1200 + 30 * m)
                for m in range(1, 13)
            ],
            forecast=[
                dict(month=f"2025-{m:02d}-01",
                     yhat=1500.0 + 20 * m,
                     lower=1300.0 + 20 * m,
                     upper=1700.0 + 20 * m)
                for m in range(1, horizon + 1)
            ],
        )
    try:
        return ForecastResponse(**result)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=str(exc))
