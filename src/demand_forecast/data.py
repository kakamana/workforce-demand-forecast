"""Synthetic monthly panel for sector-level workforce-demand forecasting.

Writes data/processed/panel.parquet with 60 months × 20 sectors and the
schema documented in data/data_card.md. Deterministic seed = 42.

Trend, 12-month seasonality, and a 1–3 month lead-time relationship between
postings and openings are injected so the model has signal to learn.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
RAW = DATA_DIR / "raw"
PROCESSED = DATA_DIR / "processed"

SECTORS = [
    "Information Technology", "Healthcare", "Construction", "Hospitality",
    "Retail", "Manufacturing", "Education", "Banking & Finance",
    "Logistics", "Real Estate", "Professional Services", "Public Sector",
    "Energy", "Telecom", "Media & Marketing", "Pharma", "Aviation",
    "Tourism", "Consumer Goods", "Legal Services",
]


def _seasonal(month_idx: np.ndarray, phase: float, amp: float) -> np.ndarray:
    return amp * np.sin(2.0 * np.pi * (month_idx + phase) / 12.0)


def make_panel(n_months: int = 60, seed: int = 42) -> pd.DataFrame:
    """Generate a 60-month × 20-sector monthly panel."""
    rng = np.random.default_rng(seed)

    start = pd.Timestamp("2020-01-01")
    months = pd.date_range(start, periods=n_months, freq="MS")
    month_idx = np.arange(n_months)

    rows = []
    for s_i, sector in enumerate(SECTORS):
        base_level = float(np.exp(rng.normal(loc=6.5, scale=0.6)))   # ~ hundreds-thousands
        sec_drift = float(rng.normal(loc=0.005, scale=0.003))
        season_phase = float(rng.uniform(0, 12))
        season_amp = float(rng.uniform(0.05, 0.20))
        post_lead = int(rng.choice([1, 2, 3], p=[0.35, 0.45, 0.20]))
        post_mult = float(rng.uniform(0.6, 1.4))

        # Pre-generate postings as the leading signal
        postings_base = base_level * post_mult
        postings = (
            postings_base
            * (1.0 + sec_drift * month_idx)
            * (1.0 + _seasonal(month_idx, season_phase, season_amp))
        )
        post_noise = rng.lognormal(0.0, 0.10, size=n_months)
        postings = (postings * post_noise).clip(min=1.0)

        # Openings are postings shifted by post_lead months + own noise + macro effect
        unemp = 4.0 + 1.5 * np.sin(2.0 * np.pi * month_idx / 36.0) + rng.normal(0, 0.4, size=n_months)
        unemp = unemp.clip(2.0, 12.0)

        openings = np.zeros(n_months)
        for t in range(n_months):
            src = postings[max(0, t - post_lead)]
            macro = 1.0 - 0.04 * (unemp[t] - 5.0)
            openings[t] = src * 0.85 * macro * rng.lognormal(0.0, 0.08)
        openings = openings.clip(min=1.0)

        # Hires ≈ 0.55 × openings; separations ≈ 0.45 × openings + noise
        hires = (openings * rng.uniform(0.45, 0.65, size=n_months)
                 * rng.lognormal(0.0, 0.05, size=n_months)).clip(min=0.0)
        seps = (openings * rng.uniform(0.35, 0.55, size=n_months)
                * rng.lognormal(0.0, 0.06, size=n_months)).clip(min=0.0)

        for t in range(n_months):
            rows.append(dict(
                month=months[t],
                sector=sector,
                openings=int(round(openings[t])),
                hires=int(round(hires[t])),
                separations=int(round(seps[t])),
                postings_count=int(round(postings[t])),
                unemployment_rate=round(float(unemp[t]), 2),
            ))

    df = pd.DataFrame(rows)
    df = df.sort_values(["sector", "month"]).reset_index(drop=True)
    return df


def write_processed() -> Path:
    PROCESSED.mkdir(parents=True, exist_ok=True)
    df = make_panel()
    out = PROCESSED / "panel.parquet"
    df.to_parquet(out, index=False)
    return out


if __name__ == "__main__":
    out = write_processed()
    print(f"wrote {len(SECTORS) * 60} rows -> {out}")
