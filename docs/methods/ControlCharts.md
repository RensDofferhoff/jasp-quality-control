# Methods Card: Statistical Process Control Charts

> **Tier 2 Analysis Specification** — Documents the statistical models, unbiasing constants, run-rule evaluations, QML option mappings, preprocessing guardrails, outputs, and reference comparisons for all six control chart analyses in `jasp-quality-control`.

- **Analysis ID(s):** `variablesChartsSubgroups`, `variablesChartsIndividuals`, `attributesCharts`, `timeWeightedCharts`, `rareEventCharts`, `multivariateControlCharts`
- **Source:** `python/modules/jasp-quality-control/src/jasp_quality_control/control_charts.py`, `_common.py`
- **Core Packages & Tier 1 Chapters:** `jasp_stats` (`safe_std`, `safe_var`, `safe_mean_and_std`, `cov2cor`, `compute_sample_acf`, `compute_acf_bartlett_bounds`), `jasp_graphs` (`decode_label`); see [Chapter 01: Foundations, Moments, Quantiles & Normality](../../../../packages/jasp-stats/docs/methods/01-foundations-moments-quantiles-normality.md) and [Chapter 03: Linear Models, GLMs, LMMs & Time Series](../../../../packages/jasp-stats/docs/methods/03-linear-glm-lmm-timeseries.md)
- **Reference R Implementation:** `jaspQualityControl` + `qcc`, `Rspc`, `fitdistrplus`, `EnvStats`, `lubridate`

---

## 1. Statistical Models, Estimators & Formulas

### 1.1 Unbiasing Constants ($c_4, c_5, d_2, d_3$)

Implemented in `c4_constants`, `known_control_stats_rs`, `d2_const`, `d3_const`, and `normal_range_constants` (`_common.py`). For subgroup size $n \ge 2$ of i.i.d. $\mathcal{N}(\mu, \sigma^2)$ observations, the standard-deviation unbiasing constant $c_4(n)$ and its complement $c_5(n)$ are evaluated in log-space for overflow safety:

```math
\log c_4(n) = \frac{1}{2}\log\!\left(\frac{2}{n - 1}\right) + \log\Gamma\!\left(\frac{n}{2}\right) - \log\Gamma\!\left(\frac{n - 1}{2}\right), \qquad c_5(n) = \sqrt{\max\!\left(0,\, 1 - c_4(n)^2\right)} \tag{1.1}
```

The expected range $d_2(n) = \mathbb{E}[W_n]$ and range standard deviation $d_3(n) = \mathrm{SD}(W_n)$ of $n$ standard normal draws $W_n = X_{(n)} - X_{(1)}$ are evaluated as follows:
- **$2 \le n \le 25$:** Exact tabulated constants (`_D2_TABLE` and `_D3_TABLE`, matching `jaspQualityControl` and `qcc`; e.g., $d_2(2) = 1.128$, $d_3(2) = 0.8525$).
- **$26 \le n \le 50$:** Exact tabulated `_D2_TABLE` for $d_2(n)$, and the cubic polynomial approximation $d_3(n) = 0.80818 - 0.0051871 n + 0.00005098 n^2 - 0.00000019 n^3$.
- **$n > 50$:** Exact Tippett (1925) integrals via vectorized Gauss–Legendre quadrature (`normal_range_constants`, 128 nodes for $d_2$ and $96 \times 96$ nodes for $\mathbb{E}[W_n^2]$):

```math
d_2(n) = 2 \int_0^\infty \!\left(1 - \Phi(y)^n - \Phi(-y)^n\right) dy, \qquad d_3(n) = \sqrt{\mathbb{E}[W_n^2] - d_2(n)^2} \tag{1.2}
```

For constant subgroup size $n$ and $k = 3$ sigma limits, the unified limit formulas below coincide with the classical Shewhart factors $A_2 = 3 / (d_2 \sqrt{n})$, $A_3 = 3 / (c_4 \sqrt{n})$, $B_3 = \max(0, 1 - 3 c_5 / c_4)$, $B_4 = 1 + 3 c_5 / c_4$, $D_3 = \max(0, 1 - 3 d_3 / d_2)$, and $D_4 = 1 + 3 d_3 / d_2$, while generalizing seamlessly to unequal subgroup sizes $n_i$ and arbitrary $k$.

### 1.2 Variables Charts for Subgroups (`variablesChartsSubgroups`)

Let subgroup $i \in \lbrace 1, \dots, m \rbrace$ have $n_i$ finite observations with sample mean $\bar{x}_i$, range $R_i = x_{(n_i), i} - x_{(1), i}$, and sample standard deviation $s_i$ ($\mathrm{ddof} = 1$). Within-subgroup $\hat{\sigma}$ is computed by `sd_xbar` across subgroups with $n_i \ge 2$:

```math
\hat{\sigma}_R = \frac{\sum_{i:\, n_i \ge 2} (n_i - 1)\, R_i / d_2(n_i)}{\sum_{i:\, n_i \ge 2} (n_i - 1)}, \qquad
\hat{\sigma}_S = \begin{cases}
\dfrac{\sum_{i:\, n_i \ge 2} h_i\, s_i / c_4(n_i)}{\sum_{i:\, n_i \ge 2} h_i}, & h_i = \dfrac{c_4(n_i)^2}{1 - c_4(n_i)^2} \quad (\text{unbiased}) \\[8pt]
\dfrac{1}{m_{\ge 2}} \sum_{i:\, n_i \ge 2} s_i & (\text{no unbiasing constant})
\end{cases} \tag{1.3}
```

When `sd_type = "pooled"` (used by time-weighted charts), $\hat{\sigma}_{\mathrm{pooled}} = s_p / c_4(\nu + 1)$ (or $s_p$ without unbiasing), where $\nu = \sum_{n_i \ge 2} (n_i - 1)$ and $s_p = \sqrt{\sum (n_i - 1) s_i^2 / \nu}$.

Let $n_{\mathrm{eff}, i}$ be either the actual subgroup count $n_i$ or the user-specified fixed size (`fixedSubgroupSize`). With center $\hat{\mu}$ (overall mean of finite measurements in the stage, or known $\mu_0$ in Phase II), scale $\hat{\sigma}$ (stage estimate or known $\sigma_0$), and limit multiplier $k$ (`controlLimitsNumberOfSigmas`, default $3$), `control_limits` computes:

```math
\begin{aligned}
\text{X-bar:} \quad & \mathrm{CL}_i = \hat{\mu}, \qquad \mathrm{LCL}_i,\, \mathrm{UCL}_i = \hat{\mu} \pm \frac{k \hat{\sigma}}{\sqrt{n_{\mathrm{eff}, i}}} \\
R\text{ chart:} \quad & \mathrm{CL}_i = d_2(n_{\mathrm{eff}, i})\, \hat{\sigma}, \qquad \mathrm{LCL}_i = \max\!\left(0,\, (d_2 - k d_3)\hat{\sigma}\right), \quad \mathrm{UCL}_i = (d_2 + k d_3)\hat{\sigma} \\
S\text{ chart (unbiased):} \quad & \mathrm{CL}_i = c_4(n_{\mathrm{eff}, i})\, \hat{\sigma}, \qquad \mathrm{LCL}_i = \max\!\left(0,\, (c_4 - k c_5)\hat{\sigma}\right), \quad \mathrm{UCL}_i = (c_4 + k c_5)\hat{\sigma} \\
S\text{ chart (no } c_4\text{):} \quad & \mathrm{CL}_i = \hat{\sigma}, \qquad \mathrm{LCL}_i = \max\!\left(0,\, \hat{\sigma} - k \frac{c_5}{c_4}\hat{\sigma}\right), \quad \mathrm{UCL}_i = \hat{\sigma} + k \frac{c_5}{c_4}\hat{\sigma}
\end{aligned} \tag{1.4}
```

When `warningLimits = True`, additional X-bar warning lines are drawn at $k = 1$ and $k = 2$. Empty subgroups ($n_i = 0$, or $n_i \le 1$ on $R$ and $S$ charts) carry forward the previous subgroup's limits via `carry_limits_over_missing_subgroups`.

### 1.3 Variables Charts for Individuals & Autocorrelation (`variablesChartsIndividuals`)

For an individual series $x_1, \dots, x_n$ and moving-range span $L \ge 2$ (`xmrChartMovingRangeLength`, default $2$), `moving_range_sigma` forms moving ranges over complete consecutive windows of length $L$:

```math
MR_i = \max_{0 \le j < L} x_{i - j} - \min_{0 \le j < L} x_{i - j} \quad (i = L, \dots, n), \qquad \overline{MR} = \mathrm{mean}(MR_i), \qquad \hat{\sigma} = \frac{\overline{MR}}{d_2(L)} \tag{1.5}
```

- **Individuals ($I$) chart:** $\mathrm{CL} = \bar{x}$, $\mathrm{LCL} = \bar{x} - k \hat{\sigma}$, $\mathrm{UCL} = \bar{x} + k \hat{\sigma}$.
- **Moving Range ($MR$) chart:** First $L - 1$ points are missing (`NaN`); $\mathrm{CL} = \overline{MR}$, $\mathrm{LCL} = \max(0, (d_2(L) - k d_3(L))\hat{\sigma})$, $\mathrm{UCL} = (d_2(L) + k d_3(L))\hat{\sigma}$.
- **Autocorrelation Plot (`_step_autocorrelation`):** Computes sample autocorrelations $\hat{\rho}_h$ ($h = 0, \dots, \min(H, n - 1)$) via `jasp_stats.compute_sample_acf` and moving-average Bartlett confidence bands $\pm z_{(1 + \gamma)/2} \sqrt{(1 + 2\sum_{j=1}^{h-1} \hat{\rho}_j^2)/n}$ via `jasp_stats.compute_acf_bartlett_bounds`, matching `stats::acf(..., ci.type = "ma")`.

### 1.4 Out-of-Control Run Rules (Nelson, Western Electric & Benneyan)

Evaluated per stage by `nelson_laws` (`_common.py`) using one-sigma zones $z_{\mathrm{up}, i} = (\mathrm{UCL}_i - \mathrm{CL}_i) / k$ and $z_{\mathrm{lo}, i} = (\mathrm{CL}_i - \mathrm{LCL}_i) / k$:

| Rule | Title | Trigger Condition in `nelson_laws` | `jaspDefault` (`xBar` / `I` / Rare) | `nelsonLaws` | `westernElectric` |
|---|---|---|---|---|---|
| Rule 1 | Beyond limit | $x_i > \mathrm{UCL}_i$ or $x_i < \mathrm{LCL}_i$ | On / On / On | On | On |
| Rule 2 | Shift | $k_2$ consecutive points strictly on same side of $\mathrm{CL}$ | $k_2 = 7$ / $7$ / Off | $k_2 = 9$ | $k_2 = 8$ |
| Rule 3 | Trend | $k_3$ consecutive strictly increasing or strictly decreasing points ($k_3 - 1$ steps) | $k_3 = 7$ / $7$ / Off | $k_3 = 6$ | Off |
| Rule 4 | Oscillation | $k_4$ consecutive points alternating up and down ($k_4 - 1$ sign flips) | Off / Off / Off | $k_4 = 14$ | Off |
| Rule 5 | Beyond 2 sigma, same side | $k_5$ of $k_5 + 1$ points beyond $\mathrm{CL} \pm 2 z$ on same side | Off / $k_5 = 2$ / Off | $k_5 = 2$ | $k_5 = 2$ |
| Rule 6 | Beyond 1 sigma, same side | $k_6$ of $k_6 + 1$ points beyond $\mathrm{CL} \pm 1 z$ on same side | Off / Off / Off | $k_6 = 4$ | $k_6 = 4$ |
| Rule 7 | Reducing variation | $k_7$ consecutive points strictly within $\mathrm{CL} \pm 1 z$ | Off / $k_7 = 15$ / Off | $k_7 = 15$ | Off |
| Rule 8 | Bimodal distribution | $k_8$ consecutive points strictly outside $\mathrm{CL} \pm 1 z$ (either side) | Off / $k_8 = 8$ / Off | $k_8 = 8$ | Off |
| Rule 9 | Benneyan test | $k_9$ consecutive points equal to $0$ (Rare Event custom only) | Off / Off / Off (custom $k_9 = 3$) | Off | Off |

Dispersion charts (`R`, `s`, `MR`) suppress Rules 5–9. Time-weighted charts evaluate Rule 1 only. If more than half of the plotted points in a stage are flagged as violations, red dot highlighting is suppressed in `control_chart_calculations` (matching `jaspQualityControl`).

### 1.5 Attributes Control Charts (`attributesCharts`)

Given complete samples with count $d_i$ and sample size or exposure $n_i$ (at original 1-based row indices $s_i$), `_step_attributes_chart` computes:

```math
\begin{aligned}
p\text{ chart:} \quad & \hat{p}_i = \frac{d_i}{n_i}, \quad \bar{p} = \frac{\sum d_i}{\sum n_i}, \quad \mathrm{SE}_i = \sqrt{\frac{\bar{p}(1 - \bar{p})}{n_i}}, \quad [\mathrm{LCL}_i, \mathrm{UCL}_i] = \left[\max(0, \bar{p} - 3\mathrm{SE}_i),\, \min(1, \bar{p} + 3\mathrm{SE}_i)\right] \\
np\text{ chart (equal } n_0\text{):} \quad & \mathrm{CL} = n_0 \bar{p}, \quad \mathrm{SE} = \sqrt{\mathrm{CL}(1 - \bar{p})}, \quad \mathrm{LCL} = \max(0, \mathrm{CL} - 3\mathrm{SE}), \quad \mathrm{UCL} = \mathrm{CL} + 3\mathrm{SE} \\
\text{Laney } p'\text{:} \quad & z_i = \frac{\hat{p}_i - \bar{p}}{\mathrm{SE}_i}, \quad \sigma_z = \frac{\mathrm{mean}_{\Delta s_i = 1}|z_i - z_{i-1}|}{1.128}, \quad [\mathrm{LCL}_i, \mathrm{UCL}_i] = \left[\max(0, \bar{p} - 3\mathrm{SE}_i\sigma_z),\, \min(1, \bar{p} + 3\mathrm{SE}_i\sigma_z)\right] \\
c\text{ chart (equal } n\text{):} \quad & \mathrm{CL} = \bar{d}, \quad \mathrm{LCL} = \max\!\left(0,\, \bar{d} - 3\sqrt{\bar{d}}\right), \quad \mathrm{UCL} = \bar{d} + 3\sqrt{\bar{d}} \\
u\text{ chart:} \quad & u_i = \frac{d_i}{n_i}, \quad \bar{u} = \frac{\sum d_i}{\sum n_i}, \quad \mathrm{SE}_i = \sqrt{\frac{\bar{u}}{n_i}}, \quad \mathrm{LCL}_i = \max(0, \bar{u} - 3\mathrm{SE}_i), \quad \mathrm{UCL}_i = \bar{u} + 3\mathrm{SE}_i \\
\text{Laney } u'\text{:} \quad & z_i = \frac{u_i - \bar{u}}{\mathrm{SE}_i}, \quad \sigma_z = \frac{\mathrm{mean}_{\Delta s_i = 1}|z_i - z_{i-1}|}{1.128}, \quad \mathrm{LCL}_i = \max(0, \bar{u} - 3\mathrm{SE}_i\sigma_z), \quad \mathrm{UCL}_i = \bar{u} + 3\mathrm{SE}_i\sigma_z
\end{aligned} \tag{1.6}
```

If any $\mathrm{SE}_i = 0$ in a Laney chart, $\sigma_z = 0$. The attributes X-mR option plots proportions $p_i = d_i / n_i$ and consecutive moving ranges $|p_i - p_{i-1}|$ (where $\Delta s_i = 1$) using $d_2(2) = 1.128$ and $d_3(2) = 0.8525$.

Run rules for attributes charts (`_attributes_tests` / `_attributes_nelson_run`, mirroring `Rspc::EvaluateRules`) are evaluated separately inside each contiguous run ($\Delta s_i = 1$): Rules 1, 2 (7 consecutive on same side), and 3 (Minitab convention: **7 consecutive strictly monotone steps, i.e., 8 points**) for all charts, plus Rules 5, 7, and 8 for the attributes X-mR Individuals panel.

### 1.6 Time-Weighted Charts: Tabular CUSUM & EWMA (`timeWeightedCharts`)

Let $\hat{\sigma}$ be the historical $\sigma_0$ (when `sdSource = "historical"`), moving-range $\overline{MR}/d_2(L)$ when all subgroup sizes satisfy $n_i \le 1$, or `sd_xbar` (`r`, `s`, or `pooled`) when $n_i \ge 2$.

- **Tabular CUSUM (`cusum_points`):** With target $\mu_0$ (`cumulativeSumChartTarget`), shift parameter $K$ (`cumulativeSumChartShiftSize`, default $0.5$), decision bound $H$ (`cumulativeSumChartNumberSd`, default $4.0$), and initial values $C_0^+ = C_0^- = 0$:

```math
C_i^+ = \max\!\left(0,\, C_{i-1}^+ + \bar{x}_i - \left(\mu_0 + \frac{K \hat{\sigma}}{\sqrt{n_i}}\right)\right), \qquad
C_i^- = \min\!\left(0,\, C_{i-1}^- + \bar{x}_i - \left(\mu_0 - \frac{K \hat{\sigma}}{\sqrt{n_i}}\right)\right) \tag{1.7}
```

with center line $\mathrm{CL} = 0$ and decision limits $\mathrm{UCL}_i = +H \hat{\sigma} / \sqrt{n_i}$, $\mathrm{LCL}_i = -H \hat{\sigma} / \sqrt{n_i}$ (carried forward over missing subgroups).

- **EWMA (`ewma_plot_statistic`, `ewma_point_sigmas`):** With smoothing weight $\lambda \in (0, 1]$ (default $0.3$), limit multiplier $L$ (default $3.0$), and initial value $Z_0 = \bar{\bar{x}}$ (overall finite stage mean):

```math
Z_i = \lambda \bar{x}_i + (1 - \lambda) Z_{i-1}, \qquad W_i = (1 - \lambda)^2 W_{i-1} + \frac{1}{n_i} \quad (W_0 = 0), \qquad \sigma_{Z, i} = \hat{\sigma} \lambda \sqrt{W_i} \tag{1.8}
```

yielding $\mathrm{CL} = \bar{\bar{x}}$ and exact time-varying limits $\mathrm{LCL}_i, \mathrm{UCL}_i = \bar{\bar{x}} \pm L \sigma_{Z, i}$.

### 1.7 Rare-Event Charts: $g$ and $t$ Charts (`rareEventCharts`)

- **$g$ chart (`g_chart_statistics`, `g_chart_probability_limit`):** For observed counts/intervals $g_1, \dots, g_n$ between rare events, the Phase I MVUE geometric rate is $\hat{p} = \frac{(n - 1)/n}{\bar{g} + 1}$ (or historical $p$ in Phase II). Probability limits at $\alpha \in \lbrace 0.00135, 0.5, 0.99865 \rbrace$ use Benneyan's interpolated geometric quantile:

```math
G_\alpha = \max\!\left(0,\, F_{\mathrm{Geom}}^{-1}(\alpha;\, p)\right), \qquad \log S(G_\alpha) = G_\alpha \log(1 - p), \qquad q(\alpha) = \max\!\left(0,\, G_\alpha - \frac{\exp(\log(1 - \alpha) - \log S(G_\alpha)) - 1}{p} - 1\right) \tag{1.9}
```

where $F_{\mathrm{Geom}}$ is parameterized as the number of failures before the first success ($\mathrm{CL} = q(0.5)$, $\mathrm{LCL} = q(0.00135)$, $\mathrm{UCL} = q(0.99865)$).

- **$t$ chart:** Observed zero intervals are replaced by $\frac{1}{2}\min(x_{>0})$. In Phase I, `distribution_parameters` fits either a 2-parameter Weibull (via overflow-safe log-space profile score root-finding with `scipy.optimize.brentq`) or Exponential ($k = 1$, $\hat{\theta} = \bar{x}$); Phase II uses user-supplied shape $k$ and scale $\theta$. Control limits are exact Weibull quantiles $F_{\mathrm{Weibull}}^{-1}(\alpha; k, \theta)$ at $\alpha \in \lbrace \Phi(-3), 0.5, \Phi(3) \rbrace$.

### 1.8 Multivariate Control Chart: Hotelling $T^2$ (`multivariateControlCharts`)

For $p \ge 2$ scale variables and $n$ Phase I training observations with sample mean vector $\bar{x}$ and sample covariance matrix $S$ ($\mathrm{ddof} = 1$), the Hotelling $T^2$ statistic and generalized variance $|S| = \det(S)$ are computed in `_step_hotelling_t2`:

```math
T_i^2 = (x_i - \bar{x})^\top S^{-1} (x_i - \bar{x}) = z_i^\top R^{-1} z_i, \qquad z_{ij} = \frac{x_{ij} - \bar{x}_j}{\sqrt{S_{jj}}} \tag{1.10}
```

where $S = \mathrm{diag}(s) R \mathrm{diag}(s)$ via `jasp_stats.cov2cor` guarantees scale-invariant singularity testing (`1 / cond_1(R) < eps`) and linear solves (`_mahalanobis_sq`). When `confidenceLevelAutomatic = True`, the nominal confidence level is $1 - \alpha = (1 - 0.0027)^p$.

- **Phase I (training) Beta control limit** (Tracy, Young & Mason, 1992; matching `qcc::limits.T2.single`):

```math
\mathrm{LCL}_1 = 0, \qquad \mathrm{UCL}_1 = \frac{(n - 1)^2}{n}\, B_{1 - \alpha;\, p/2,\, (n - p - 1)/2} \tag{1.11}
```

- **Phase II (test) $F$ prediction limit** (when a `stage` variable with $\ge 2$ levels defines training vs. test rows; matching `qcc::mqcc(..., pred.limits = TRUE)`):

```math
\mathrm{LCL}_2 = 0, \qquad \mathrm{UCL}_2 = \frac{p (n + 1) (n - 1)}{n (n - p)}\, F_{1 - \alpha;\, p,\, n - p} \tag{1.12}
```

---

## 2. QML Option Mapping & Defaults

### Shared Control Chart Rules & Report Options

| Analysis(es) | UI / QML Option | Python Field | Default | Role |
|---|---|---|---|---|
| Subgroups, Individuals, Rare Events | `testSet`, `rule1`–`rule9`, `rule*Value` | `test_set`, `rule1`–`rule9`, `rule*_value` | `"jaspDefault"` | Selects preset or custom Nelson/Western Electric/Benneyan run rules (`ControlChartRulesMixin` / `RareEventChartsOptions`). |
| Subgroups, Individuals, Time-Weighted, Rare Events | `report`, `reportMetaData`, `report*Text` | `report`, `report_meta_data`, `report_*_text` | `False`, `True`, `""` | Switches output to a compact printable metadata table plus plot(s). |

### Per-Analysis Options

| Analysis ID | UI / QML Option | Python Field | Default | Mathematical Role |
|---|---|---|---|---|
| `variablesChartsSubgroups` | `dataFormat`, `subgroupSizeType`, `manualSubgroupSizeValue`, `groupingVariableMethod` | `data_format`, `subgroup_size_type`, `manual_subgroup_size_value`, `grouping_variable_method` | `"longFormat"`, `"manual"`, `5.0`, `"newLabel"` | Reshapes long data into subgroup matrix (`reshape_subgroup_long_to_wide`) by fixed chunks, `sameLabel`, or `newLabel` runs. |
| `variablesChartsSubgroups` | `chartType`, `xBarAndSUnbiasingConstant`, `subgroupSizeUnequal`, `fixedSubgroupSizeValue` | `chart_type`, `xbar_and_s_unbiasing_constant`, `subgroup_size_unequal`, `fixed_subgroup_size_value` | `"xBarAndS"`, `True`, `"actualSizes"`, `5` | Chooses X-bar & S vs. X-bar & R, toggles $c_4$ unbiasing, and chooses actual vs. fixed $n_{\mathrm{eff}}$. |
| `variablesChartsSubgroups` | `warningLimits`, `knownParameters`, `knownParametersMean`, `knownParametersSd`, `controlLimitsNumberOfSigmas` | `warning_limits`, `known_parameters`, `known_parameters_mean`, `known_parameters_sd`, `control_limits_number_of_sigmas` | `False`, `False`, `0.0`, `3.0`, `3.0` | Adds $1\sigma / 2\sigma$ X-bar warning lines, enables Phase II known $(\mu_0, \sigma_0)$, and sets $k$. |
| `variablesChartsIndividuals` | `xmrChart`, `xmrChartMovingRangeLength`, `controlLimitsNumberOfSigmas` | `xmr_chart`, `xmr_chart_moving_range_length`, `control_limits_number_of_sigmas` | `True`, `2.0`, `3.0` | Controls I-MR display, moving-range span $L \ge 2$, and sigma multiplier $k$. |
| `variablesChartsIndividuals` | `autocorrelationPlot`, `autocorrelationPlotLagsNumber`, `autocorrelationPlotCiLevel` | `autocorrelation_plot`, `autocorrelation_plot_lags_number`, `autocorrelation_plot_ci_level` | `False`, `25.0`, `0.95` | Computes sample ACF up to $H$ lags with Bartlett MA confidence interval. |
| `attributesCharts` | `attributesChart`, `attributesChartDefectivesChartType`, `attributesChartDefectsChartType` | `attributes_chart`, `attributes_chart_defectives_chart_type`, `attributes_chart_defects_chart_type` | `"defectives"`, `"npChart"`, `"cChart"` | Dispatches to $p$, $np$, Laney $p'$, $c$, $u$, Laney $u'$, or attributes X-mR. |
| `timeWeightedCharts` | `cumulativeSumChart*` (`NumberSd`, `ShiftSize`, `Target`, `SdSource`, `SdMethod`, `SdValue`, `AverageMovingRangeLength`) | `cumulative_sum_chart_*` | `True`, $H = 4.0$, $K = 0.5$, $\mu_0 = 0.0$, `"data"`, `"averageMovingRange"`, `3.0`, `2` | Configures tabular CUSUM parameters and Phase I/II $\sigma$ source (`r`, `s`, `pooled`, or MR). |
| `timeWeightedCharts` | `exponentiallyWeightedMovingAverageChart*` (`SigmaControlLimits`, `Lambda`, `SdSource`, `SdMethod`, `SdValue`, `MovingRangeLength`) | `exponentially_weighted_moving_average_chart_*` | `False`, $L = 3.0$, $\lambda = 0.3$, `"data"`, `"averageMovingRange"`, `3.0`, `2` | Configures EWMA smoothing $\lambda$, limit width $L$, and Phase I/II $\sigma$ source. |
| `rareEventCharts` | `dataType`, `dataTypeDates*`, `dataTypeInterval*` | `data_type`, `data_type_dates_*`, `data_type_interval_*` | `"dataTypeDates"`, `"dateTime"`, `"dm"`, `"HM"`, `"opportunities"`, `"HM"` | Parses native Polars `Date`/`Datetime`/`Time`/`Duration` or string timestamps (`dmy`, `mdy`, `ymd`, `dm`, `md`; `H`, `HM`, `HMS`, `Ip`, `IMp`) into intervals. |
| `rareEventCharts` | `gChart*`, `tChart*` | `g_chart*`, `t_chart*` | `gChart = True`, `"data"`, `0.5`; `tChart = False`, `"weibull"`, `"data"`, `2.0`, `2.0` | Selects Phase I MLE/MVUE vs. Phase II historical parameters for $g$ and $t$ charts. |
| `multivariateControlCharts` | `variables`, `stage`, `trainingLevel`, `axisLabels`, `confidenceLevelAutomatic`, `confidenceLevel` | `variables`, `stage`, `training_level`, `axis_labels`, `confidence_level_automatic`, `confidence_level` | `[]`, `""`, `""`, `""`, `True`, `0.95` | Selects $p \ge 2$ variables, optional Phase I/II stage split, and confidence level. |
| `multivariateControlCharts` | `centerTable`, `covarianceMatrixTable`, `tSquaredValuesTable`, `addTsqToData`, `tsqColumn`, `plotColorScheme` | `center_table`, `covariance_matrix_table`, `t_squared_values_table`, `add_tsq_to_data`, `tsq_column`, `plot_color_scheme` | `False`, `False`, `False`, `None`, `""`, `"standard"` | Enables auxiliary tables, exports row-aligned $T^2$ computed column, and toggles colorblind palette. |

---

## 3. Data Preprocessing, Scaling, Factor Encoding, Guardrails & Caching

1. **Temporal & unit-aware decoding (`_common.py`):** Native Polars `Duration` columns are converted to float via `col_to_float_array` respecting `ColumnMeta.duration_unit` (defaulting to seconds) and `resolve_measurement_unit` appends `(<unit>)` to plot y-axis titles. Native `Date`, `Datetime`, and `Time` label columns are formatted cleanly in ISO notation and thinned to at most 6 angled ticks (`_temporal_index_axis`). D11 column tokens are decoded via `decode_col` and table keys use `slug`.
2. **Trailing empty rows & stage alignment:** `variablesChartsSubgroups` trims trailing completely empty rows (`qc_remove_trailing_empty_rows`). Rows lacking a stage assignment are removed (with a note); in manual long format, `remove_observations_without_stage_manual_subgroups` preserves subgroup alignment and drops only subgroups containing no staged observations. If a subgroup spans multiple stages, only the first stage is assigned and a warning callout is shown.
3. **Hard data guardrails:**
   - All six analyses reject `±Inf` in numeric measurement columns.
   - `variablesChartsSubgroups`: rejects all size-1 subgroups (`max_obs_per_row <= 1`), warns when $R$ chart subgroup size $> 5$, and errors when $R$ chart subgroup size $> 50$.
   - `variablesChartsIndividuals`: requires $\ge 2$ finite observations; `moving_range_sigma` raises `QcDataError` if any stage lacks $L$ consecutive finite points; ACF errors if any missing values interrupt the series.
   - `attributesCharts`: rejects negative values, non-integer defective/defect counts, non-positive sizes/exposures, $d_i > n_i$ for binomial charts, unequal sample sizes for $np$ and $c$ charts, and absence of any consecutive pair ($\Delta s_i = 1$) for moving-range / Laney charts.
   - `rareEventCharts`: rejects unparseable date/time columns and negative inter-event intervals; stage transitions reset the first interval of the new stage to `NaN`; auto-selects `minutes`, `hours`, or `days` based on finite interval magnitudes.
   - `multivariateControlCharts`: requires $p \ge 2$, $\ge 3$ finite observations per variable, nonzero variance per variable, $\ge 2$ stage levels when `stage` is set (preserving original `jasp.factor_levels` order, never sorting alphabetically), $n_{\mathrm{train}} \ge \max(3, p + 2)$, and non-singular correlation matrix ($1/\mathrm{cond}_1(R) \ge \varepsilon_{\mathrm{mach}}$). Rows are filtered for complete cases on `variables` and `stage` only (never dropped for missing `axisLabels`).
4. **Content-addressed caching (`@jasp.step(cache="auto")`):** `_step_control_chart_calc`, `_step_autocorrelation`, `_step_attributes_chart`, and `_step_hotelling_t2` isolate all statistical calculations from Altair chart construction and report assembly.

---

## 4. Output Tables, Plots & Footnotes

- **Variables Subgroups & Individuals:** Vertically concatenated Vega-Lite v6 control charts (`alt.vconcat` of X-bar + S/R or I + MR) with step-after control limits (dashed in Phase I, solid in Phase II), green center line, red limit lines, right-margin `CL`/`LCL`/`UCL` text annotations, stage dividers, and red violation markers; optional ACF bar plot with Bartlett red bands; and per-chart test-violation tables (`Test results for <chart> chart`, with footnote *"Points where a test failed."* or single-row *"No test violations occurred."*).
- **Attributes Charts:** Single control chart (or vertically stacked I + MR chart for attributes X-mR) with line breaks across omitted missing-sample gaps and stepped limits when $n_i$ varies, plus per-chart Nelson test table.
- **Time-Weighted & Rare-Event Charts:** Individual CUSUM (upper and lower traces), EWMA, $g$, and $t$ control charts with corresponding test-violation tables (CUSUM labels each point with `Point i - upper` or `Point i - lower`).
- **Multivariate Control Chart:** Hotelling $T^2$ chart (supporting `"standard"` blue/red and `"colorblind"` Okabe–Ito blue/orange palettes, with Phase I/II divider when staged), **Hotelling $T^2$ Control Chart Summary** table (reporting $p$, $n$, confidence level, $\mathrm{LCL}$, $\mathrm{UCL}$, and generalized variance $|S|$), optional **Variable Centers**, **Covariance Matrix**, and **Hotelling $T^2$ Values** tables, plus optional row-aligned `output_column` export (`tsqColumn`) mapped back to original `__row_id`.

---

## 5. Known Differences vs. `jaspQualityControl` R & Reference R Packages

| Area | `jaspQualityControl` R + `qcc` / `Rspc` / `fitdistrplus` | `jasp-quality-control` (Python NG) |
|---|---|---|
| **$d_2, d_3$ for $n > 50$** | `jaspQualityControl` restricts $R$ chart limits to $n \le 50$ using lookup tables + cubic $d_3$ fit. | Preserves the exact $n \le 50$ table/polynomial parity and guards $R$ charts at $n > 50$, while adding exact Tippett (1925) Gauss–Legendre quadrature (`normal_range_constants`) for internal callers at $n > 50$. |
| **Multivariate $T^2$ Conditioning** | `qcc::mqcc` inverts the raw sample covariance matrix $S$ directly, which can spuriously flag well-conditioned variables on vastly different scales as singular. | Factors $S = \mathrm{diag}(s) R \mathrm{diag}(s)$ via `jasp_stats.cov2cor` and checks `1 / cond_1(R) < eps` before solving $R^{-1} z$, making singularity detection and Mahalanobis distances completely scale-invariant. |
| **Generalized Variance $\lvert S \rvert$** | Reported as a summary scalar in `Hotelling T² Control Chart Summary` (no separate subgroup $\lvert S \rvert$ chart in `multivariateControlCharts`). | Exact match: reports $\det(S)$ in the summary table alongside Phase I Beta and Phase II $F$ limits. |
| **Native Date/Time/Duration Columns** | `lubridate` string parsing only. | Supports native Polars `Date`, `Datetime`, `Time`, and `Duration` columns with automatic measurement-unit axis titles and thinned temporal x-axes in addition to `lubridate`-compatible string format tokens. |
| **Attributes Run Rules vs. Variables Run Rules** | `attributesCharts.R` delegates to `Rspc::EvaluateRules` (Minitab 7-step / 8-point Rule 3), whereas subgroup/individual charts use `commonQualityControl.R` (7-point / 6-step Rule 3). | Preserves this exact distinction between `_attributes_nelson_run` and `nelson_laws` to maintain full parity with `jaspQualityControl`. |
