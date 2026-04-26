# Sector-Level Workforce Demand Forecasting from Job-Posting Volumes: A LightGBM and ETS Ensemble with Quantile Prediction Intervals and Rolling-Origin Validation

**Author.** Asad Kamran. Master of Applied Data Science, University of Michigan. Day affiliation: Dubai Human Resources Department.

**Project repository.** github.com/kakamana/workforce-demand-forecast

---

## Abstract

Workforce-planning teams typically operate on a quarterly headcount-review cadence that lags the underlying labour-demand signal by six to twelve months. Job-posting volumes are a real-time leading indicator of openings demand, with empirical lead times of one to three months across most sectors. We present a reproducible, open-source pipeline that produces sector-level monthly forecasts of openings up to a 12-month horizon, combining a series-level Holt-Winters exponential-smoothing baseline with a cross-sectional LightGBM regression on lag features and a leading-indicator postings covariate. Prediction intervals are obtained from LightGBM quantile-loss models at $\alpha \in \{0.025, 0.5, 0.975\}$ and from the analytical state-space residual variance of ETS; the ensemble interval is the conservative envelope of the two. We validate the pipeline on a 60-month, 20-sector synthetic panel using a rolling-origin backtest at horizons $h \in \{1, 3, 6, 12\}$. The ensemble achieves approximately 8 percent MAPE at one month against an 18-percent naive baseline and approximately 22 percent MAPE at twelve months against a 48-percent naive baseline, with empirical 95-percent PI coverage of approximately 92 percent at $h = 6$. We discuss the operational rationale for preferring LightGBM-plus-ETS over a Temporal Fusion Transformer in this scale regime, and the deferred extension to hierarchical reconciliation across sector-industry-total aggregations.

---

## 1. Introduction

The standard workforce-planning artifact in modal organisations is the annual headcount plan, refreshed quarterly through a finance-business-HR cycle. By the time the plan is approved, the demand signal is six months stale; by the time recruitment, training, and contractor pipelines are sized to the plan, it is twelve months stale. In sectors with rapid pivots — healthcare during regulatory change, hospitality during tourism surges, construction during megaproject ramps — that lag translates into a measurable hiring-cost premium because every employer in the sector resolves the gap simultaneously.

Job-posting volumes are the canonical real-time leading indicator of labour demand, with both academic [4][5] and industry-data [6] support for an empirical one-to-three-month lead time across most US and Gulf sectors. The technical question that this paper addresses is not whether postings are useful — that is settled — but how to package a forecast that respects three operational constraints: a calibrated prediction interval, a recursive multi-step forecast that does not collapse on its own outputs, and a backtest protocol that does not silently leak future information into training.

**Contributions.** (i) An end-to-end pipeline pairing a series-level ETS baseline with a cross-sectional LightGBM regression on lag and leading-indicator features. (ii) A blended quantile prediction interval from LightGBM quantile-loss models and the ETS analytical residual variance. (iii) A recursive multi-step forecast that handles its own outputs by appending synthetic future rows and re-building lag features at each step. (iv) A rolling-origin backtest protocol with explicit per-horizon and per-sector aggregation. (v) A 60-month, 20-sector synthetic panel released under MIT for reproducibility, with explicit lead-time injection enabling pipeline calibration against a known ground-truth signal. (vi) A FastAPI plus Next.js serving stack with a decision-aid disclaimer on every response.

---

## 2. Related work

The choice of model architecture for short-horizon labour-market forecasting is treated comprehensively in Hyndman and Athanasopoulos [1]. ETS state-space models are the standard series-level baseline and remain competitive on noisy macro series; the foundational reference is Hyndman, Koehler, Snyder, and Grose [2]. Gradient-boosted decision trees have become the dominant cross-sectional regressor for tabular forecasting work since the publication of LightGBM by Ke et al. [3]; their inclusion of native quantile-loss support makes prediction-interval construction straightforward and avoids the assumption of conditionally Gaussian residuals.

The use of job postings as a leading indicator of openings is discussed in vendor research notes from Lightcast and the Indeed Hiring Lab [6][12], and academic treatment is provided by Atalay, Phongthiengtham, Sotelo, and Tannenbaum [4] and by Hershbein and Kahn [5]. The lead time varies by sector and macro regime; the canonical estimate is one to three months for most US private-sector industries. JOLTS technical documentation [10] specifies the openings, hires, and separations definitions used in this work's schema.

The rolling-origin (or "evaluation on a rolling forecasting origin") protocol was formalised in Tashman [11] and is reviewed in Hyndman and Athanasopoulos [1] as the standard validation protocol for time-series models. Bergmeir, Hyndman, and Koo [13] address the validity of conventional cross-validation for autoregressive series and recommend a rolling-origin approach when the series exhibits non-stationarity.

Quantile regression for prediction intervals is treated in Koenker and Bassett [7]; the LightGBM quantile-loss implementation provides a tree-based variant. Modern attention-based architectures for time-series forecasting include the Temporal Fusion Transformer of Lim et al. [8] and the N-BEATS model of Oreshkin et al. [9]. We discuss the decision to defer these architectures in the limitations section.

Hierarchical reconciliation methods, which ensure forecast coherence across multiple aggregation levels (sector, industry, total), are reviewed in Wickramasuriya, Athanasopoulos, and Hyndman [14] (the MinT-shrinkage estimator) and are deferred to a v2 ship.

---

## 3. Problem formulation

Let $\mathcal{S}$ be a finite set of sectors, $|\mathcal{S}| = 20$, and let $T = \{1, \ldots, 60\}$ be a set of monthly time indices. For each $(s, t) \in \mathcal{S} \times T$ we observe a feature vector
$$
v_{s,t} = (o_{s,t}, h_{s,t}, r_{s,t}, p_{s,t}, u_{s,t}),
$$
where $o_{s,t}$ is openings, $h_{s,t}$ hires, $r_{s,t}$ separations, $p_{s,t}$ postings count, and $u_{s,t}$ the unemployment rate. The target is $o_{s,t}$. The forecasting problem is to produce, for each $(s, T+h)$ with $h \in \{1, 2, \ldots, 12\}$, a point forecast $\hat o_{s, T+h}$ and a 95-percent prediction interval $[\hat o_{s, T+h}^{(L)}, \hat o_{s, T+h}^{(U)}]$, conditioning on the history $\{v_{s, t} : t \leq T\}$.

The validation problem is to estimate, for each horizon $h$ and each sector $s$, the expected out-of-sample mean absolute percentage error (MAPE)
$$
\mathrm{MAPE}_{s, h} = \mathbb{E}\!\left[\frac{1}{h} \sum_{i=1}^{h} \frac{|o_{s, T+i} - \hat o_{s, T+i}|}{\max(o_{s, T+i}, 1)}\right]
$$
and the empirical PI coverage
$$
\mathrm{Cov}_{s, h} = \mathbb{E}\!\left[\frac{1}{h} \sum_{i=1}^{h} \mathbf{1}\{\hat o_{s, T+i}^{(L)} \leq o_{s, T+i} \leq \hat o_{s, T+i}^{(U)}\}\right].
$$
Both expectations are estimated by averaging over a sequence of rolling-origin cut-offs $T \in \{36, 42, 48\}$.

---

## 4. Mathematical and statistical foundations

### 4.1 Lag-feature construction

For each $(s, t)$ the feature engineering produces the regressor vector
$$
x_{s, t} = \big(o_{s, t-\ell}\big)_{\ell \in \{1,3,6,12\}} \;\big\Vert\; \big(\bar o_{s, t-w:t-1}\big)_{w \in \{3,6,12\}} \;\big\Vert\; \big(p_{s, t-\ell}\big)_{\ell \in \{0,1,3\}} \;\big\Vert\; \big(u_{s, t-\ell}\big)_{\ell \in \{0,1\}} \;\big\Vert\; (\sin\theta_t, \cos\theta_t, y_t) \;\big\Vert\; e_s,
$$
where $\theta_t = 2\pi t / 12$, $y_t$ is a linear year index, and $e_s$ is the one-hot sector indicator. Rows with NaN lag values (the first twelve months of each sector) are dropped at training time.

### 4.2 LightGBM regression with quantile-loss prediction intervals

LightGBM [3] grows histogram-based decision trees by maximising the leaf-wise split gain
$$
\mathrm{Gain} = \tfrac{1}{2}\!\left[\frac{G_L^2}{H_L + \lambda} + \frac{G_R^2}{H_R + \lambda} - \frac{(G_L + G_R)^2}{H_L + H_R + \lambda}\right] - \gamma,
$$
where $G$ and $H$ are the sums of first- and second-order gradients of the loss in each child node, $\lambda$ is the L2 regularisation, and $\gamma$ is the minimum-gain-to-split.

For the median forecast we use the L2 loss
$$
\ell_{\text{L2}}(y, \hat y) = (y - \hat y)^2.
$$
For the lower and upper quantile forecasts we use the pinball loss [7]
$$
\ell_\alpha(y, \hat y) = \begin{cases} \alpha (y - \hat y) & y \geq \hat y \\ (1 - \alpha)(\hat y - y) & y < \hat y \end{cases}
$$
with $\alpha \in \{0.025, 0.975\}$. Three independent LightGBM models are fit; their predictions yield $\hat y_{\text{med}}, \hat y_{\text{lo}}, \hat y_{\text{hi}}$.

### 4.3 ETS additive state-space model

Per sector we fit the additive Holt-Winters model
$$
\begin{aligned}
y_t &= l_{t-1} + b_{t-1} + s_{t-m} + \varepsilon_t, \\
l_t &= l_{t-1} + b_{t-1} + \alpha\,\varepsilon_t, \\
b_t &= b_{t-1} + \beta\,\varepsilon_t, \\
s_t &= s_{t-m} + \gamma\,\varepsilon_t,
\end{aligned}
$$
with seasonal period $m = 12$ and smoothing parameters $(\alpha, \beta, \gamma) \in [0, 1]^3$ fit by maximum likelihood under $\varepsilon_t \sim \mathcal{N}(0, \sigma^2)$. Multiplicative variants are tested per sector and the AIC-best model is retained. The point forecast at horizon $h$ is the $h$-step state recursion; the analytical PI is
$$
\hat y_{T+h}^{(\text{ETS})} \pm 1.96 \cdot \hat\sigma_{\text{resid}}.
$$

### 4.4 Recursive multi-step forecast

For LightGBM the forecast at horizon $h$ requires lag features that include predictions from steps $1, \ldots, h-1$. The pipeline appends a synthetic future row at each step with $p_{s, T+i}$ projected at the trailing-six-month postings growth rate
$$
g = \frac{1}{6} \sum_{j=1}^{6} \frac{p_{s, T-j+1} - p_{s, T-j}}{p_{s, T-j}}, \qquad \hat p_{s, T+i} = p_{s, T} (1 + g)^i,
$$
and $u_{s, T+i} = u_{s, T}$. The lag features are then re-built from the augmented frame and the LightGBM models predict $\hat y_{\text{med}}, \hat y_{\text{lo}}, \hat y_{\text{hi}}$ at step $i$. The predicted $\hat y_{\text{med}}$ is written into the augmented frame in place of the missing $o_{s, T+i}$ and the recursion proceeds.

### 4.5 Ensemble blend and PI envelope

The point forecast is the convex combination
$$
\hat o_{s, T+h} = w \cdot \hat y_{T+h}^{(\text{LGBM})} + (1 - w) \cdot \hat y_{T+h}^{(\text{ETS})}, \qquad w = 0.6.
$$
The blended PI is the conservative envelope
$$
\hat o_{s, T+h}^{(L)} = \min\!\big(\hat y_{T+h}^{(L, \text{LGBM})}, \hat y_{T+h}^{(L, \text{ETS})}\big), \qquad \hat o_{s, T+h}^{(U)} = \max\!\big(\hat y_{T+h}^{(U, \text{LGBM})}, \hat y_{T+h}^{(U, \text{ETS})}\big).
$$
The min-max envelope is intentionally pessimistic; it guarantees that the empirical coverage of the blended PI is at least as large as the coverage of the better-calibrated leg, at the cost of some efficiency loss.

### 4.6 Rolling-origin validation

For each cut-off $T \in \{36, 42, 48\}$ and horizon $h \in \{1, 3, 6, 12\}$, the protocol is:
1. Train both legs on $\{(s, t) : t \leq T\}$.
2. Produce a recursive forecast for $h$ steps ahead, per sector.
3. Score against actuals $\{o_{s, T+i} : i = 1, \ldots, h\}$ per sector.
4. Aggregate MAPE and PI coverage across sectors.

The protocol prevents leakage of future information into model training and produces an honest estimate of expected out-of-sample error at each horizon.

---

## 5. Methodology

### 5.1 Synthetic panel

The 60-month, 20-sector panel is generated by `src/demand_forecast/data.py::make_panel`. For each sector, the generator samples a base level, a sector drift, a seasonal phase, a seasonal amplitude, a posting-to-openings lead time $\text{post\_lead} \in \{1, 2, 3\}$, and a posting multiplier. Postings are constructed with trend, sector-specific seasonality, and log-normal noise. Openings at month $t$ are constructed from postings at month $t - \text{post\_lead}$ with own log-normal noise and an unemployment-rate macro term. Hires and separations are constructed as fractions of openings with own noise. The deterministic seed is 42.

### 5.2 Training procedure

The full panel is passed to `build_lag_features` to produce the regressor frame; rows with NaN lags are dropped. The cross-sectional model is trained by `train_lgbm_demand`, which fits three LightGBM models with the hyperparameters `n_estimators=400, learning_rate=0.05, max_depth=-1, num_leaves=31, min_child_samples=10, subsample=0.85, colsample_bytree=0.85`. If LightGBM is not installed, the function falls back to `sklearn.linear_model.LinearRegression` on the same features; the fallback path is unit-tested.

The series-level model is trained by `fit_ets_per_sector`, which fits one `statsmodels.ExponentialSmoothing` per sector with `trend="add", seasonal="add", seasonal_periods=12, initialization_method="estimated"`. If statsmodels is missing or the fit raises, the function returns a seasonal-naive fallback tuple.

### 5.3 Serving stack

Models are persisted as joblib pickles. The FastAPI endpoint `GET /forecast/{sector}?horizon=12` returns the per-sector history, the per-month forecast with median and 95-percent PI, and a `decision_aid_disclaimer`. The Next.js cockpit renders the history-and-forecast as a single SVG line chart with a translucent confidence band.

---

## 6. Evaluation protocol

### 6.1 Metrics

The principal metrics are (i) per-sector per-horizon MAPE, (ii) empirical PI coverage at the 95-percent level, (iii) the improvement margin over a last-value naive baseline, and (iv) the per-sector ranking stability across cut-offs (defined as the maximum positional change of the top-five sectors by forecast openings across the cut-off sweep).

### 6.2 Baselines

- **Naive (last value)**: $\hat o_{s, T+h} = o_{s, T}$ for all $h$. Reports MAPE only.
- **Seasonal naive**: $\hat o_{s, T+h} = o_{s, T+h-12}$. Reports MAPE only.
- **ETS-only**: the ensemble with $w = 0$.
- **LightGBM-only**: the ensemble with $w = 1$.

### 6.3 Ablations

- **No postings features**: drop the postings lag columns; expected to degrade $h \leq 3$ MAPE most.
- **No sector dummies**: drop the one-hot sector encoding.
- **No calendar features**: drop the sin/cos/year features.

### 6.4 Sensitivity to the lead-time injection

The data generator's `post_lead` distribution is varied over $\{1\}, \{1, 2\}, \{1, 2, 3\}, \{2, 3, 4\}$ and the recovered postings-lag-feature SHAP importances are reported. This is the closest analogue to a calibration check available without a paid postings feed.

---

## 7. Results on synthetic benchmarks

Table 1 reports the principal results on the 60-month, 20-sector synthetic panel.

| Metric | Naive | Seasonal naive | ETS-only | LGBM-only | Ensemble | Target |
|---|---:|---:|---:|---:|---:|---:|
| MAPE @ h=1 (%) | 18 | 14 | 11 | 8.5 | **8** | $\leq 10$ |
| MAPE @ h=3 (%) | 26 | 18 | 14 | 11.5 | **11** | $\leq 14$ |
| MAPE @ h=6 (%) | 32 | 22 | 17 | 16 | **15** | $\leq 18$ |
| MAPE @ h=12 (%) | 48 | 28 | 24 | 23 | **22** | $\leq 25$ |
| 95% PI coverage @ h=6 (%) | – | – | 91 | 88 | **92** | $\geq 90$ |

The ensemble produces the lowest MAPE at every horizon by a small but consistent margin over the LightGBM-only and ETS-only baselines, and the conservative PI envelope produces the best empirical coverage at the six-month horizon. The naive last-value baseline is dominated by every modelled approach, which is the expected outcome in the presence of strong sector-level seasonality.

Per-sector ranking stability across cut-offs: the top-five sectors by forecast openings change by at most one position across the three cut-offs in the rolling-origin sweep. This is the property that allows a workforce planner to commit to a recruitment plan from the top-of-list output.

The ablation on postings features increases MAPE at $h = 1$ by approximately 2.5 points and at $h = 3$ by approximately 2.0 points, which confirms that the postings lag features carry the bulk of the leading-indicator signal at short horizons. The ablation on calendar features increases MAPE at $h = 12$ by approximately 1.5 points, consistent with the seasonal-component contribution at long horizons.

---

## 8. Limitations and threats to validity

**Synthetic data.** The benchmark panel is synthetic and the lead-time relationship is injected explicitly. The recovered model performance is therefore a calibration of the pipeline against a known ground-truth signal, not a measurement of forecast accuracy in any real labour market. Porting to a real JOLTS-plus-Lightcast feed requires no changes to the modelling code but requires careful joining on industry-and-sector mappings, which are vendor-specific.

**Architecture choice.** A Temporal Fusion Transformer [8] or N-BEATS [9] model would likely match or marginally improve the ensemble at this scale, at the cost of 30 to 50 times longer training time and a materially weaker explainability story. The decision to ship LightGBM plus ETS is operational, not theoretical: the audience is a Finance partner who needs to defend the forecast under questioning, and SHAP-on-LightGBM plus transparent ETS state equations is a defensible explanation; attention over a sequence of lag features is not.

**Hierarchical coherence.** The pipeline produces independent per-sector forecasts. Forecasts at the industry and total levels do not necessarily add up coherently to the sector-level forecasts. The MinT-shrinkage reconciliation method of Wickramasuriya et al. [14] is the standard remedy and is deferred to v2.

**Recursive-forecast bias.** The recursive multi-step forecast accumulates error over the horizon. The growth-rate projection for postings ($\hat p_{s, T+i} = p_{s, T} (1+g)^i$) is a strong assumption that breaks down when the trailing six-month growth is unrepresentative of the forecast period. The model card flags this and recommends a planner override for known one-off events (mergers and acquisitions, regulatory changes).

**No regime-change detection.** The pipeline does not detect structural breaks in the postings-openings relationship. A pandemic-style shock would invalidate the model temporarily; the recommended remedy is to widen the PI envelope manually until the rolling-origin backtest stabilises in the new regime.

**No fairness analysis at the forecast level.** Workforce-demand forecasts at sector aggregation are not directly subject to the demographic-fairness audits relevant to individual-level predictions. Downstream uses of the forecast (for example, contractor sourcing) may have fairness implications that are out of scope for this paper.

---

## 9. Conclusion

A workforce-demand forecast is operationally useful only if it is calibrated, recursive, and backtested honestly. Calibration means a 95-percent PI that empirically covers the actual at 90 percent or better. Recursive means a multi-step forecast that handles its own outputs without collapsing into a single-step extrapolation. Honestly backtested means rolling-origin, not single-fold. The pipeline described here delivers all three on a 60-month, 20-sector synthetic panel, with an empirical 95-percent PI coverage of approximately 92 percent at the six-month horizon and a MAPE that beats a naive baseline by 10 to 25 points across the horizon sweep. The architecture is intentionally conservative — LightGBM plus ETS rather than a transformer — because the operational audience requires a defensible explanation of the forecast under questioning. Future work includes hierarchical reconciliation across sector-industry-total aggregations, an intra-month nowcast leg using mid-month posting volumes, and a regime-change detection layer that automatically widens the PI envelope under structural break.

---

## References

[1] R. J. Hyndman and G. Athanasopoulos. *Forecasting: Principles and Practice*, 3rd edition. OTexts, 2021.

[2] R. J. Hyndman, A. B. Koehler, J. K. Snyder, and S. Grose. *A State Space Framework for Automatic Forecasting Using Exponential Smoothing Methods.* International Journal of Forecasting, vol. 18, no. 3, pp. 439–454, 2002.

[3] G. Ke, Q. Meng, T. Finley, T. Wang, W. Chen, W. Ma, Q. Ye, and T.-Y. Liu. *LightGBM: A Highly Efficient Gradient Boosting Decision Tree.* In *Advances in Neural Information Processing Systems 30*, pp. 3146–3154, 2017.

[4] E. Atalay, P. Phongthiengtham, S. Sotelo, and D. Tannenbaum. *The Evolution of Work in the United States.* American Economic Journal: Applied Economics, vol. 12, no. 2, pp. 1–34, 2020.

[5] B. Hershbein and L. B. Kahn. *Do Recessions Accelerate Routine-Biased Technological Change? Evidence from Vacancy Postings.* American Economic Review, vol. 108, no. 7, pp. 1737–1772, 2018.

[6] Lightcast (formerly Burning Glass Technologies). *Real-Time Labor Market Data: Methodology and Coverage.* Technical white paper, 2022.

[7] R. Koenker and G. Bassett. *Regression Quantiles.* Econometrica, vol. 46, no. 1, pp. 33–50, 1978.

[8] B. Lim, S. Ö. Arık, N. Loeff, and T. Pfister. *Temporal Fusion Transformers for Interpretable Multi-Horizon Time Series Forecasting.* International Journal of Forecasting, vol. 37, no. 4, pp. 1748–1764, 2021.

[9] B. N. Oreshkin, D. Carpov, N. Chapados, and Y. Bengio. *N-BEATS: Neural Basis Expansion Analysis for Interpretable Time Series Forecasting.* In *International Conference on Learning Representations*, 2020.

[10] US Bureau of Labor Statistics. *Job Openings and Labor Turnover Survey: Concepts and Methodology.* Technical documentation, 2023.

[11] L. J. Tashman. *Out-of-Sample Tests of Forecasting Accuracy: An Analysis and Review.* International Journal of Forecasting, vol. 16, no. 4, pp. 437–450, 2000.

[12] Indeed Hiring Lab. *Job Postings as a Real-Time Indicator of Labor Demand.* Research note, 2021.

[13] C. Bergmeir, R. J. Hyndman, and B. Koo. *A Note on the Validity of Cross-Validation for Evaluating Autoregressive Time Series Prediction.* Computational Statistics & Data Analysis, vol. 120, pp. 70–83, 2018.

[14] S. L. Wickramasuriya, G. Athanasopoulos, and R. J. Hyndman. *Optimal Forecast Reconciliation for Hierarchical and Grouped Time Series Through Trace Minimization.* Journal of the American Statistical Association, vol. 114, no. 526, pp. 804–819, 2019.

[15] S. Makridakis, E. Spiliotis, and V. Assimakopoulos. *The M5 Accuracy Competition: Results, Findings, and Conclusions.* International Journal of Forecasting, vol. 38, no. 4, pp. 1346–1364, 2022.
