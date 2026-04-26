# Methodology — LightGBM + ETS + lag features

Two complementary models, one ensemble:
1. **Series-level baseline** — ETS state-space per sector (captures level + trend + seasonality without covariates).
2. **Cross-sectional uplift** — LightGBM on lag features and the leading-indicator (`postings_count`) covariate.

We blend the two with a fixed weight chosen on backtest, and report both individually.

---

## 1. Lag-feature construction

For each `(sector, month)` row we add:

- `lag_1, lag_3, lag_6, lag_12` of `openings`
- `roll_mean_3, roll_mean_6, roll_mean_12` of `openings`
- `postings_lag_0, postings_lag_1, postings_lag_3` of `postings_count`
- `unemployment_lag_0, unemployment_lag_1` of `unemployment_rate`
- Calendar: `month_sin`, `month_cos`, `year_idx`
- Sector one-hot dummies

The lag set is chosen to capture short-term inertia (1m, 3m), the dominant business cycle (12m), and the cross-sector lead-time of postings (which we expect to be 1–3 months).

## 2. LightGBM regression

Objective: regression with L2 loss; quantile-loss models at `α ∈ {0.025, 0.5, 0.975}` for the prediction interval.

Standard LightGBM split-gain on a histogrammed numeric grid:

$$
\text{Gain} = \tfrac{1}{2}\left[\frac{G_L^2}{H_L + \lambda} + \frac{G_R^2}{H_R + \lambda} - \frac{(G_L+G_R)^2}{H_L+H_R+\lambda}\right] - \gamma
$$

with $G$ the sum of gradients, $H$ the sum of Hessians, $\lambda$ the L2 penalty, $\gamma$ the minimum-gain-to-split.

## 3. ETS (statsmodels) — Holt-Winters state space

The additive ETS(A,A,A) model:

$$
\begin{aligned}
y_t &= l_{t-1} + b_{t-1} + s_{t-m} + \varepsilon_t \\
l_t &= l_{t-1} + b_{t-1} + \alpha\,\varepsilon_t \\
b_t &= b_{t-1} + \beta\,\varepsilon_t \\
s_t &= s_{t-m} + \gamma\,\varepsilon_t
\end{aligned}
$$

with seasonal period $m = 12$. Multiplicative variants are tested per sector and the AIC-best is kept.

## 4. Prediction interval

LightGBM PI from quantile models. ETS PI from the analytical state-space variance. The blended forecast PI is the conservative envelope of the two.

## 5. Rolling-origin backtest

For horizon $h \in \{1, 3, 6, 12\}$:
- For each cut-off $T \in \{36, 39, 42, …, 48\}$ months:
  - Train on $[1, T]$, predict $[T+1, T+h]$.
  - Record per-sector MAPE and PI coverage.
- Aggregate across cut-offs and sectors.

## 6. Ensemble weight

A fixed weight `w` (default 0.6 to LightGBM, 0.4 to ETS) is selected by minimising backtest MAPE at $h=6$. Per-sector weights are an obvious extension.

## 7. Fallback behaviour

If `lightgbm` is not installed, `models.py` falls back to `sklearn.linear_model.LinearRegression` on the same lag features. If `statsmodels` is not installed, the ETS leg is dropped and only the cross-sectional model is reported. The fallback path is unit-tested.

## 8. References
- Hyndman & Athanasopoulos, *Forecasting: Principles and Practice*, 3rd ed., 2021.
- Ke et al., *LightGBM: A Highly Efficient Gradient Boosting Decision Tree*, NeurIPS 2017.
- Hyndman, Koehler, Snyder, Grose, *A state space framework for automatic forecasting using exponential smoothing methods*, IJF 2002.
