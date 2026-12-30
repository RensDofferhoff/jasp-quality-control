# Methods Card: Process Capability Studies

> **Tier 2 Analysis Specification** — Documents the normal and non-normal capability indices, within vs. overall variance estimators, confidence intervals, Box–Cox / Yeo–Johnson / Johnson data transformations, Anderson–Darling goodness-of-fit tests, probability plots, QML option mappings, and reference comparisons for `processCapabilityStudies` in `jasp-quality-control`.

- **Analysis ID(s):** `processCapabilityStudies`
- **Source:** `python/modules/jasp-quality-control/src/jasp_quality_control/capability.py`, `_common.py`
- **Core Packages & Tier 1 Chapters:** `jasp_stats` (`safe_mean_and_std`, `safe_std`, `shapiro_wilk`, `ad_norm_test`), `jasp_graphs` (`pretty_breaks`, `decode_label`); see [Chapter 01: Foundations, Moments, Quantiles & Normality](../../../../packages/jasp-stats/docs/methods/01-foundations-moments-quantiles-normality.md)
- **Reference R Implementation:** `jaspQualityControl` + `SixSigma`, `qualityTools`, `goftest`, `fitdistrplus`, `EnvStats`, `flexsurv`, `jaspBase` (`BoxCoxLambda`, `YeoJohnsonLambda`, `Johnson`)

---

## 1. Statistical Models, Estimators & Formulas

### 1.1 Within-Subgroup vs. Overall Standard Deviation

For a stage containing $n$ total finite observations arranged into $m$ subgroups of sizes $n_1, \dots, n_m$:

- **Overall (total) standard deviation:** Sample standard deviation $\hat{\sigma}_o = \sqrt{\frac{1}{n - 1}\sum_{j=1}^n (x_j - \bar{x})^2}$ via `jasp_stats.safe_mean_and_std(..., ddof=1)`.
- **Within-subgroup standard deviation ($\hat{\sigma}_w$) and effective degrees of freedom ($\nu_w$):** Computed by `_within_sd_and_df`:
  - **Subgroup size $> 1$:** Uses `sd_xbar` with `rBar` ($\hat{\sigma}_R$, $\nu_w = 0.9 \sum_{n_i \ge 2}(n_i - 1)$), `sBar` ($\hat{\sigma}_S$ with optional $c_4$ unbiasing, $\nu_w = f(\bar{n})\sum_{n_i \ge 2}(n_i - 1)$ where `_s_bar_df_factor` maps $\lfloor \bar{n} \rfloor \in \lbrace 2, 3, 4, 5, 6, 8, 10, 18, 65 \rbrace \mapsto \lbrace 0.88, 0.92, 0.94, 0.95, 0.96, 0.97, 0.98, 0.99, 1.00 \rbrace$), or `pooled` ($\hat{\sigma}_{\mathrm{pooled}} = s_p / c_4(\nu_w + 1)$ if unbiased, $\nu_w = \sum_{n_i \ge 2}(n_i - 1)$).
  - **Subgroup size $= 1$ (individuals):** With moving-range span $w \ge 2$ (`controlChartSdEstimationMethodMeanMovingRangeLength`), chooses `meanMovingRange` ($\hat{\sigma}_w = \overline{MR}_w / d_2(w)$), `medianMovingRange` ($\hat{\sigma}_w = \mathrm{median}(MR_w) / d_4(w)$ using `_MEDIAN_RANGE_D4` for $w \in \lbrace 2, \dots, 10 \rbrace$ and $d_2(w)$ otherwise), or `msr` (mean square successive differences $\hat{\sigma}_w = \sqrt{\frac{1}{2}\mathrm{mean}((x_i - x_{i-1})^2)}$). Here $\nu_w$ equals the number of complete moving-range windows of length $w$.
  - Historical mean ($\mu_0$) or historical within SD ($\sigma_{w, 0}$) overrides $\hat{\mu}$ or $\hat{\sigma}_w$; when historical SD is active, $\nu_w$ is unset so $C_p / C_{pk}$ confidence intervals are suppressed.

### 1.2 Normal Capability & Performance Indices, Z-Levels, CIs & PPMs

Implemented in `_compute_normal_stage_metrics`. Let $\mathrm{LSL}$, $T$, and $\mathrm{USL}$ denote the lower specification limit, target, and upper specification limit (each optional; marking a limit as a physical boundary `LB`/`UB` omits indices requiring that tail):

```math
C_p = \frac{\mathrm{USL} - \mathrm{LSL}}{6\hat{\sigma}_w}, \qquad
C_{pL} = \frac{\hat{\mu} - \mathrm{LSL}}{3\hat{\sigma}_w}, \qquad
C_{pU} = \frac{\mathrm{USL} - \hat{\mu}}{3\hat{\sigma}_w}, \qquad
C_{pk} = \min(C_{pL},\, C_{pU}) \tag{1.1}
```

Overall performance indices $P_p, P_{pL}, P_{pU}, P_{pk}$ apply the identical formulas with $\hat{\sigma}_o$ in place of $\hat{\sigma}_w$. Taguchi's target-centered index $C_{pm}$ uses $\tau = \sqrt{\frac{1}{n}\sum_{j=1}^n (x_j - T)^2}$:

```math
C_{pm} = \begin{cases}
\dfrac{\mathrm{USL} - \mathrm{LSL}}{6\tau}, & \text{if } \mathrm{LSL}, \mathrm{USL} \text{ set and } T = \dfrac{\mathrm{LSL} + \mathrm{USL}}{2} \\[8pt]
\dfrac{\min(T - \mathrm{LSL},\, \mathrm{USL} - T)}{3\tau}, & \text{if } \mathrm{LSL}, \mathrm{USL} \text{ set and } T \neq \dfrac{\mathrm{LSL} + \mathrm{USL}}{2} \\[8pt]
\dfrac{\mathrm{USL} - T}{3\tau} \;\text{ or }\; \dfrac{T - \mathrm{LSL}}{3\tau}, & \text{if one-sided specification}
\end{cases} \tag{1.2}
```

Sigma levels and benchmark $Z$ values are $Z_{\mathrm{ST}} = 3 C_{pk}$, $Z_{\mathrm{LT}} = 3 P_{pk}$, $Z_{\mathrm{bench, ST}} = \Phi^{-1}(1 - p_{\mathrm{tot}, w})$, and $Z_{\mathrm{bench, LT}} = \Phi^{-1}(1 - p_{\mathrm{tot}, o})$, where $p_{\mathrm{tot}, s} = \bar{\Phi}((\hat{\mu} - \mathrm{LSL})/\hat{\sigma}_s) + \bar{\Phi}((\mathrm{USL} - \hat{\mu})/\hat{\sigma}_s)$ (summing only active non-boundary tails). Observed and expected defect rates in parts per million (PPM) are $10^6 \cdot \hat{p}_{\mathrm{obs}}$, $10^6 \cdot p_{o}$, and $10^6 \cdot p_{w}$.

Two-sided $(1 - \alpha)$ confidence intervals (`processCapabilityTableCiLevel`, default $0.90$, $z_{1 - \alpha/2} = \Phi^{-1}(1 - \alpha/2)$):

```math
\begin{aligned}
\mathrm{CI}(C_p) &= \left[\hat{C}_p \sqrt{\frac{\chi^2_{\alpha/2,\, \nu_w}}{\nu_w}},\; \hat{C}_p \sqrt{\frac{\chi^2_{1 - \alpha/2,\, \nu_w}}{\nu_w}}\right], \qquad
\mathrm{CI}(P_p) = \left[\hat{P}_p \sqrt{\frac{\chi^2_{\alpha/2,\, n - 1}}{n - 1}},\; \hat{P}_p \sqrt{\frac{\chi^2_{1 - \alpha/2,\, n - 1}}{n - 1}}\right] \\
\mathrm{CI}(C_{pk}) &= \hat{C}_{pk} \pm z_{1 - \alpha/2} \sqrt{\frac{1}{9n} + \frac{\hat{C}_{pk}^2}{2\nu_w}}, \qquad
\mathrm{CI}(P_{pk}) = \hat{P}_{pk} \pm z_{1 - \alpha/2} \sqrt{\frac{1}{9n} + \frac{\hat{P}_{pk}^2}{2(n - 1)}} \\
\mathrm{CI}(C_{pm}) &= \left[\hat{C}_{pm} \sqrt{\frac{\chi^2_{\alpha/2,\, \nu_{pm}}}{\nu_{pm}}},\; \hat{C}_{pm} \sqrt{\frac{\chi^2_{1 - \alpha/2,\, \nu_{pm}}}{\nu_{pm}}}\right], \qquad
\nu_{pm} = \frac{n(1 + a^2)^2}{1 + 2a^2}, \quad a = \frac{\hat{\mu} - T}{\hat{\sigma}_o}
\end{aligned} \tag{1.3}
```

### 1.3 Non-Normal Capability Analysis (8 Parametric Families)

`distribution_parameters` (`_common.py`) estimates parameters (supporting any subset of fixed historical parameters via `_build_fix_arg`) for eight non-normal families:

| Distribution | Support | Parameters $(\beta, \theta, \gamma)$ | Estimation Method |
|---|---|---|---|
| `weibull` | $x > 0$ | Shape $\beta$, scale $\theta$ | Unit-scaled log-space profile score root (`scipy.optimize.brentq`); closed-form $\hat{\theta}$ if $\beta$ fixed. |
| `lognormal` | $x > 0$ | Log mean $\beta$, log SD $\theta$ | Sample mean & $\mathrm{ddof} = 1$ SD of $\log x$ (matching `EnvStats::elnorm` MVUE) when free; closed-form MLE if one fixed. |
| `3ParameterLognormal` | $x > \gamma$ | Log mean $\beta$, log SD $\theta$, threshold $\gamma$ | Cohen (1951) profile-LL initialization (`_elnorm3_start`) refined by unconstrained Nelder–Mead on $(\beta, \log\theta, \log(x_{\min} - \gamma))$. |
| `3ParameterWeibull` | $x > \gamma$ | Shape $\beta$, scale $\theta$, threshold $\gamma$ | Unit-scaled Nelder–Mead on $(\log\beta, \log\theta, \log(x_{\min} - \gamma))$ with degeneracy guard $\beta > 1$ when $\gamma$ is free. |
| `gamma` | $x > 0$ | Shape $\beta$, scale $\theta = 1/\mathrm{rate}$ | Minka / Jensen-gap `brentq` solver (`qc_gamma_mle`) with asymptotic series for $\beta \ge 10^3$. |
| `exponential` | $x \ge 0$ | Scale $\theta = 1/\mathrm{rate}$ | Closed-form MLE $\hat{\theta} = \bar{x}$. |
| `logistic` | $x \in \mathbb{R}$ | Location $\beta$, scale $\theta$ | Standardized BFGS MLE of exact log-likelihood. |
| `loglogistic` | $x > 0$ | Log-scale location $\beta = \log s$, scale $\theta = 1/k$ | Fits `logistic` to $\log x$ (matching `flexsurv::dllogis` convention). |

`_compute_non_normal_stage_metrics` supports two ISO/Minitab capability methods (`nonNormalMethod`):

- **Percentile method (`"percentile"`, ISO 22514-2):** Let $Q(p)$ denote the fitted distribution quantile (`_dist_ppf`):

```math
P_p = \frac{\mathrm{USL} - \mathrm{LSL}}{Q(0.99865) - Q(0.00135)}, \qquad
P_{pL} = \frac{Q(0.5) - \mathrm{LSL}}{Q(0.5) - Q(0.00135)}, \qquad
P_{pU} = \frac{\mathrm{USL} - Q(0.5)}{Q(0.99865) - Q(0.5)}, \qquad
P_{pk} = \min(P_{pL},\, P_{pU}) \tag{1.4}
```

- **Non-conformance / Z-score method (`"nonConformance"`, alias `"zScore"`):** Evaluates exact lower/upper tail probabilities $(F(q), S(q))$ via `_dist_cdf_sf_scalar` and converts the smaller tail via `_normal_quantile_from_tails` ($z_{\mathrm{LSL}} = \Phi^{-1}(F(\mathrm{LSL}))$, $z_{\mathrm{USL}} = \Phi^{-1}(F(\mathrm{USL}))$):

```math
P_{pL} = -\frac{z_{\mathrm{LSL}}}{3}, \qquad P_{pU} = \frac{z_{\mathrm{USL}}}{3}, \qquad P_p = \frac{z_{\mathrm{USL}} - z_{\mathrm{LSL}}}{6}, \qquad P_{pk} = \min(P_{pL},\, P_{pU}) \tag{1.5}
```

Expected PPMs are $10^6 \cdot F(\mathrm{LSL})$ and $10^6 \cdot S(\mathrm{USL})$.

### 1.4 Data Transformations (Box–Cox, Yeo–Johnson & Johnson)

Implemented in `_step_transform_data` and `_transform_specs`. Measurements, LSL, USL, and Target are transformed jointly (with strict domain boundary validation):

- **Box–Cox (`boxCox`, `boxCoxAuto`):** Requires $x + s > 0$ (`shift` $= s$). With continuity adjustment (`dataTransformationContinuityAdjustment = True`), $y = ((x + s)^\lambda - 1) / \lambda$ (and $\ln(x + s)$ at $\lambda = 0$). Without continuity adjustment (`False`, default), $y = (x + s)^\lambda$ for $\lambda > 0$, $\ln(x + s)$ for $\lambda = 0$, and $y = -(x + s)^\lambda$ for $\lambda < 0$ (negated by `_box_cox_keep_order` to preserve specification ordering). Automatic $\lambda \in [-5, 5]$ minimizes one of three objectives (`_box_cox_auto_lambda`):
  1. `loglik`: $\frac{n}{2}\log(\mathrm{RSS}_{\mathrm{grp}}(\lambda)/n) - (\lambda - 1)\sum \log(x_i + s)$ (grouped within-subgroup RSS when $n_{\mathrm{cols}} > 1$, total RSS otherwise).
  2. `sd`: grouped RSS of the scale-invariant transform $y_i^{\ast}(\lambda) = ((x_i + s)^\lambda - 1)/(\lambda g^{\lambda - 1})$ where $g = \exp(\overline{\log(x + s)})$.
  3. `movingRange`: lag-2 average moving range $\frac{1}{1.128(n - 1)}\sum |y_i^{\ast}(\lambda) - y_{i-1}^{\ast}(\lambda)|$.
- **Yeo–Johnson (`yeoJohnson`, `yeoJohnsonAuto`):** Supports all $x \in \mathbb{R}$:

```math
y(x; \lambda) = \begin{cases}
\dfrac{(x + 1)^\lambda - 1}{\lambda}, & x \ge 0,\; \lambda \neq 0 \\
\ln(x + 1), & x \ge 0,\; \lambda = 0 \\
-\dfrac{(-x + 1)^{2 - \lambda} - 1}{2 - \lambda}, & x < 0,\; \lambda \neq 2 \\
-\ln(-x + 1), & x < 0,\; \lambda = 2
\end{cases} \tag{1.6}
```

Automatic $\lambda \in [-5, 5]$ maximizes the profile normal log-likelihood $-\frac{n}{2}(\log(2\pi\hat{\sigma}_y^2) + 1) + (\lambda - 1)\sum \mathrm{sgn}(x_i)\ln(1 + |x_i|)$.

- **Johnson family (`johnson`):** Slifker & Shapiro (1980) / Chou, Polansky & Mason (1998) quantile-ratio selection (`_johnson_fit`). For candidate $z \in [0.25, 1.25]$, sample quantiles at $\Phi(-3z), \Phi(-z), \Phi(z), \Phi(3z)$ define $x_l = q_2 - q_1$, $x_m = q_3 - q_2$, $x_u = q_4 - q_3$, and $QR = (x_u x_l) / x_m^2$. Candidates are $\lbrace S_L, S_B \rbrace$ if $QR < 1$ and $\lbrace S_L, S_U \rbrace$ if $QR \ge 1$:

```math
\begin{aligned}
S_B\text{ (bounded } \epsilon < x < \epsilon + \lambda\text{):} \quad & y = \gamma + \eta \ln\!\left(\frac{x - \epsilon}{\lambda + \epsilon - x}\right) \\
S_L\text{ (lower-bounded } x > \epsilon\text{):} \quad & y = \gamma + \eta \ln(x - \epsilon) \\
S_U\text{ (unbounded):} \quad & y = \gamma + \eta \sinh^{-1}\!\left(\frac{x - \epsilon}{\lambda}\right)
\end{aligned} \tag{1.7}
```

Bounded scalar optimization (`xatol = 1.2207e-4`, with 101-point grid fallback) maximizes the Shapiro–Wilk statistic $W$ (`jasp_stats.shapiro_wilk`) of $y$.

### 1.5 Anderson–Darling Goodness-of-Fit & Probability Plots

For sorted observations $x_{(1)} \le \dots \le x_{(n)}$ and fitted distribution $F$ with survival function $S = 1 - F$, `_anderson_darling_stat` evaluates the log-space Anderson–Darling statistic:

```math
A^2 = -n - \frac{1}{n} \sum_{i=1}^n (2i - 1)\left[\log F(x_{(i)}) + \log S(x_{(n + 1 - i)})\right] \tag{1.8}
```

P-values follow D'Agostino & Stephens (1986): `jasp_stats.ad_norm_test` for Normal with $n > 7$ (and piecewise Table 4.9 formula for $n \le 7$, lognormal, and 3P lognormal); small-sample adjusted $A^{2\ast}$ with log-linear upper-tail table interpolation (`_log_linear_tail_pvalue`) for Weibull / 3P Weibull, Exponential (Table 4.11), Logistic / Log-logistic (Table 4.22), and Gamma (Table 4.21, linearly interpolated in $1/\beta$ between $\beta = 1$ and $\beta = \infty$).

Empirical plotting positions (`_rank_probabilities`, using average ranks $r_i$ for ties):
- `bernard`: $(r_i - 0.3) / (n + 0.4)$
- `herdJohnson`: $r_i / (n + 1)$
- `hazen`: $(r_i - 0.5) / n$
- `kaplanMeier`: $r_i / n$ with the maximum point adjusted to $p_{\mathrm{prior}} + 0.9(1 - p_{\mathrm{prior}})$

Pointwise 95% probability-plot confidence bands use delta-method quantile standard errors derived from closed-form observed/expected Fisher information matrices (`_weibull_observed_varcov`, `_logistic_observed_varcov`, `_gamma_observed_varcov`, plus normal/lognormal $s\sqrt{1/n + z_p^2 / (2n - 3)}$ and exponential $\hat{Q}(p)/\sqrt{n}$).

---

## 2. QML Option Mapping & Defaults

| UI / QML Option | Python Field | Default | Mathematical Role & Dispatch |
|---|---|---|---|
| `dataFormat`, `measurementLongFormat`, `measurementsWideFormat`, `subgroup`, `stages*`, `axisLabels` | `data_format`, `measurement_long_format`, `measurements_wide_format`, `subgroup`, `stages_*`, `axis_labels` | `"longFormat"`, `""`, `[]` | Long vs. wide subgroup extraction via `_step_extract_and_reshape`. |
| `subgroupSizeType`, `manualSubgroupSizeValue`, `groupingVariableMethod`, `subgroupSizeUnequal`, `fixedSubgroupSizeValue` | `subgroup_size_type`, `manual_subgroup_size_value`, `grouping_variable_method`, `subgroup_size_unequal`, `fixed_subgroup_size_value` | `"manual"`, `5`, `"newLabel"`, `"actualSizes"`, `5` | Controls subgroup reshaping and control-chart effective subgroup sizes. |
| `dataTransformation`, `dataTransformationShift`, `dataTransformationLambda`, `dataTransformationMethod`, `dataTransformationContinuityAdjustment` | `data_transformation`, `data_transformation_shift`, `data_transformation_lambda`, `data_transformation_method`, `data_transformation_continuity_adjustment` | `"none"`, `0.0`, `0.0`, `"loglik"`, `False` | Selects `none`, `boxCox`, `boxCoxAuto`, `yeoJohnson`, `yeoJohnsonAuto`, or `johnson`. |
| `capabilityStudyType`, `historicalMean*`, `historicalStdDev*` | `capability_study_type`, `historical_mean*`, `historical_std_dev*` | `"normalCapabilityAnalysis"`, `False`, `0.0`, `False`, `1.0` | Dispatches Normal vs. Non-Normal capability and historical parameter overrides. |
| `nonNormalDistribution`, `nonNormalMethod`, `historical{Shape,Location,Scale,LogMean,LogStdDev,Threshold}*` | `non_normal_distribution`, `non_normal_method`, `historical_*` | `"weibull"`, `"percentile"`, all `False` (`1.0`) | Chooses among the 8 non-normal families, `"percentile"` vs. `"nonConformance"` (`"zScore"`), and fixed parameter arguments. |
| `lowerSpecificationLimit*`, `target*`, `upperSpecificationLimit*` | `lower_specification_limit*`, `target*`, `upper_specification_limit*` | All `False`; `-1.0`, `0.0`, `1.0`; boundaries `False` | Sets LSL/LB, Target, and USL/UB; boundary flags suppress inapplicable one-sided indices. |
| `processCapabilityPlot*`, `processCapabilityTable*` | `process_capability_plot*`, `process_capability_table*` | Plots/tables `True`, `10` bins, x-axis `"none"`, CI `True` at `0.90`, $Z$ / $Z_{\mathrm{bench}}$ `False` | Controls capability plot (including `"none"` / `"thin"` / `"compress"` axis compression), CI level, and sigma-level columns. |
| `controlChart`, `controlChartType`, `xBarMovingRangeLength`, `xmrChartMovingRangeLength`, `xmrChartSpecificationLimits` | `control_chart`, `control_chart_type`, `xbar_moving_range_length`, `xmr_chart_moving_range_length`, `xmr_chart_specification_limits` | `True`, `"xBarS"`, `2`, `2`, `False` | Chooses `xBarS`, `xBarR`, `xBarMR` (subgroups + moving range of means `MMR`), or `xmr`. |
| `histogram*`, `probabilityPlot*`, `nullDistribution` | `histogram*`, `probability_plot*`, `null_distribution` | `True`, density `True`, `10` bins (`"left"`), prob plot `True`, `"bernard"`, `"normal"` | Configures pre-binned histogram overlay, probability plot rank method, grid lines, and tested distribution (normal or any of the 8 non-normal families). |
| `controlChartSdEstimationMethod*`, `controlChartSdUnbiasingConstant`, `controlLimitsNumberOfSigmas` | `control_chart_sd_estimation_method_*`, `control_chart_sd_unbiasing_constant`, `control_limits_number_of_sigmas` | `"sBar"`, `"meanMovingRange"`, `2`, `True`, `3.0` | Selects within-SD estimator (`sBar`, `rBar`, `pooled`; `meanMovingRange`, `medianMovingRange`, `msr`) and $c_4$ unbiasing. |
| `report`, `report*` | `report`, `report_*` | `False`, component flags `True` | Generates a unified Process Capability Report section with metadata and selected diagnostics. |

---

## 3. Data Preprocessing, Scaling, Factor Encoding, Guardrails & Caching

1. **Multi-stage run ordering (`_stage_slices`):** Stages are segmented via `qc_stage_index(..., runs=True)`, preserving recurring stage occurrences (e.g., `A`, `B`, `A`) rather than merging alphabetically. Every multi-stage summary, capability, probability, and non-conformance table labels Stage 1 as Baseline (`BL`) and appends explicit `Change (<stage> vs. BL)` difference rows/columns.
2. **Within-capability validity under transformations (`_within_process_valid`):** Within-subgroup $\hat{\sigma}_w$ and $C_p / C_{pk}$ tables/curves are computed for `none`, `boxCox`, `boxCoxAuto`, and `yeoJohnson`, and intentionally suppressed for `yeoJohnsonAuto` and `johnson` (global sample-dependent transforms). Measurement unit labels (`resolve_measurement_unit`) are applied only when `dataTransformation == "none"`.
3. **Validation guardrails:**
   - Rejects empty datasets and any `±Inf` values.
   - Specification ordering checks reject $\mathrm{USL} < \mathrm{LSL}$ and targets outside $[\mathrm{LSL}, \mathrm{USL}]$.
   - Box–Cox rejects any $x + s \le 0$ in measurements or active specification limits; Johnson $S_B$ / $S_L$ rejects specification limits outside $(\epsilon, \epsilon + \lambda)$ or $(\epsilon, \infty)$.
   - Positive-support non-normal distributions (`weibull`, `lognormal`, `gamma`, `loglogistic`) reject measurements $\le 0$; `exponential` rejects $< 0$; 3-parameter distributions reject historical thresholds $\ge \min(x)$.
   - `xBarR` warns when subgroup size $> 5$ and errors when $> 50$; subgroup control charts error when subgroup size is $1$.
4. **Per-stage `@jasp.step(cache="auto")` boundaries:** `_step_extract_and_reshape`, `_step_transform_data`, `_step_control_chart`, `_step_stage_normal_stats`, `_step_fit_stage_distribution`, and `_step_stage_probability_analysis` are invoked in loops **outside** each step so editing options or single stages maximizes CAS reuse.

---

## 4. Output Tables, Plots & Footnotes

1. **Data Transformation Section** (when active): Markdown display of the exact transformation formula plus **Parameters of the transform** table ($\text{shift}, \lambda$, or Johnson $\eta, \gamma, \lambda, \epsilon$) with estimation footnotes.
2. **Control Chart Section:** Upper and lower Vega-Lite v6 charts (`X-bar & s/R/mR` or `X-mR`, optionally overlaying `LSL`/`Target`/`USL` on X-mR) plus per-chart Nelson test-violation tables.
3. **Histogram Section:** Per-stage pre-binned histogram (honoring left/right closed bin boundaries) with optional fitted density curve scaled by $n \cdot \Delta x$.
4. **Probability Table & Plot Section:** **Summary of test against the `<distribution>` distribution** table ($N$, fitted parameters, Anderson–Darling $A^2$, p-value, plus multi-stage `Change` rows) and linearized Vega-Lite v6 probability plot(s) with log-scale measurement ticks (for lognormal/Weibull/log-logistic and 3P variants), fitted line, and 95% dashed red delta-method confidence bands.
5. **Capability Study Section:**
   - **Process summary** table ($\mathrm{LSL}/\mathrm{LB}$, Target, $\mathrm{USL}/\mathrm{UB}$, $N$, Mean, Total SD, and Within SD or non-normal distribution parameters).
   - **Capability of the process** histogram plot with total and within normal (or non-normal) density curves, `LSL`/`Target`/`USL` markers, and optional broken-axis compression (`//` markers when `xAxisModification = "compress"`).
   - **Process capability (within)** ($C_p, C_{pL}, C_{pU}, C_{pk}$, CIs, $Z_{\mathrm{ST}}, Z_{\mathrm{bench, ST}}$), **Process performance (total)** ($P_p, P_{pL}, P_{pU}, P_{pk}$, CIs, $Z_{\mathrm{LT}}, Z_{\mathrm{bench, LT}}$, $C_{pm}$ with CI), and **Non-conformance statistics** (`ppm < LSL`, `ppm > USL`, `ppm total` for Observed, Expected total, and Expected within).

---

## 5. Known Differences vs. `jaspQualityControl` R & Reference R Packages

| Area | `jaspQualityControl` R + `SixSigma` / `fitdistrplus` / `goftest` | `jasp-quality-control` (Python NG) |
|---|---|---|
| **3P Weibull & 3P Lognormal MLE** | Relies on `EnvStats::elnorm3` and `fitdistrplus::fitdist` (which can overflow on large-magnitude measurements or stall near boundary thresholds). | Uses unit-scale normalization (`_qc_unit_scale`), Cohen (1951) profile-LL starts, and unconstrained log-transformed optimization with explicit $\beta > 1$ degeneracy guard when the 3P Weibull threshold is free. |
| **Weibull & Gamma MLE Stability** | `fitdistrplus::fitdist` uses generic Nelder–Mead / BFGS on raw data. | Weibull uses overflow-free log-space profile score root-finding (`brentq`); Gamma uses Minka's Jensen-gap `brentq` solver with asymptotic series for $\beta \ge 10^3$ (matching `.qcGammaMle` in `jaspQualityControl`). |
| **Non-Normal Capability Z-Score Tails** | Direct `qnorm(F(q))` loses precision or hits $\pm\infty$ when $F(q)$ is close to $1$. | `_normal_quantile_from_tails` selects the smaller of $F(q)$ and $S(q)$ and uses `scipy.stats.norm.isf` / `ppf`, preserving finite $P_{pU}$ / $P_p$ in extreme tails. |
| **Observed Fisher Covariance Conditioning** | Direct $2 \times 2$ matrix inversion in probability-plot confidence bands. | Factors observed information via correlation form (`_weibull_observed_varcov`, `_logistic_observed_varcov`, `_gamma_observed_varcov`) to remain numerically well-conditioned across arbitrary unit scales. |
| **Report Mode Layout** | Renders a single composite grid image (`gridExtra::grid.arrange`). | Renders a structured, interactive `process_capability_report` section containing native APA tables and interactive Vega-Lite v6 plots. |
