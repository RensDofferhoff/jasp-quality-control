# Methods Card: Measurement Systems Analysis (MSA)

> **Tier 2 Analysis Specification** — Documents the exact statistical estimators, ANOVA variance components, gauge capability indices, agreement statistics, binary Probability of Detection GLM, QML option mappings, guardrails, and reference comparisons for all seven MSA analyses in `jasp-quality-control`.

- **Analysis ID(s):** `msaGaugeRR`, `msaGaugeRRnonrep`, `msaGaugeLinearity`, `msaType1Gauge`, `msaTestRetest`, `msaAttribute`, `probabilityOfDetection`
- **Source:** `python/modules/jasp-quality-control/src/jasp_quality_control/msa.py`, `_common.py`
- **Core Packages & Tier 1 Chapters:** `jasp_stats` (`safe_std`, `safe_var`, `safe_corrcoef_pair`, `fit_glm_irls`, `link_inv`, `link_fun`, `dmu_deta`, `unit_deviance`), `jasp_graphs` (`histogram_bin_edges`, `gaussian_kde`, `decode_label`); see [Chapter 01: Foundations, Moments, Quantiles & Normality](../../../../packages/jasp-stats/docs/methods/01-foundations-moments-quantiles-normality.md), [Chapter 02: Nonparametric Tests, Correlations, Post-Hoc & Resampling](../../../../packages/jasp-stats/docs/methods/02-nonparametric-correlations-posthoc-resampling.md), and [Chapter 03: Linear Models, GLMs, LMMs & Time Series](../../../../packages/jasp-stats/docs/methods/03-linear-glm-lmm-timeseries.md)
- **Reference R Implementation:** `jaspQualityControl` + `SixSigma`, `psych` (`cohen.kappa`), `irr` (`kappam.fleiss`), `stats` (`glm`, `aov`, `lm`, `t.test`, `cor`)

---

## 1. Statistical Models, Estimators & Formulas

### 1.1 Type 1 Instrument Capability (`msaType1Gauge`)

Implemented in `_compute_type1_gauge`. Given $n$ repeated measurements $x_1, \dots, x_n$ of a single reference master with known value $r$, tolerance range $T$, percent-of-tolerance allowance $k$ (`percentToleranceForCg`, default $20$), and study variation multiplier $M$ (`studyVarianceMultiplier`, default $6$):

```math
\begin{aligned}
\mathrm{Bias} &= \bar{x} - r, \qquad \%\mathrm{Bias} = \frac{|\mathrm{Bias}|}{T}\times 100, \qquad \mathrm{SV} = M s \quad \left(s = \sqrt{\frac{1}{n - 1}\sum_{i=1}^n (x_i - \bar{x})^2}\right) \\
C_g &= \frac{(k / 100)\, T}{\mathrm{SV}}, \qquad C_{gk} = \frac{(k / 200)\, T - |\bar{x} - r|}{\mathrm{SV} / 2}, \qquad \%\mathrm{Var}(\text{rep.}) = \frac{k}{C_g}, \qquad \%\mathrm{Var}(\text{rep. \& bias}) = \frac{k}{C_{gk}}
\end{aligned} \tag{1.1}
```

Tolerance bounds displayed on the table and run chart are $r \pm (k / 200) T$. The two-sided one-sample $t$ test evaluates $H_0: \mathrm{Bias} = 0$ with $t = \mathrm{Bias} / (s / \sqrt{n})$, $\mathrm{df} = n - 1$, and confidence interval $\mathrm{Bias} \pm t_{1 - \alpha/2, n - 1} (s / \sqrt{n})$.

### 1.2 Crossed (Type 2) & Automatic (Type 3) Gauge R&R (`msaGaugeRR`)

Implemented in `_compute_crossed_gauge_rr` for balanced designs with $a$ operators, $b$ parts, and $r \ge 2$ replicates per cell ($N = abr$):

- **Type 2 (crossed, $a \ge 2$):** Fits the two-way ANOVA with interaction (`Part`, `Operator`, `Part * Operator`, `Repeatability`). Under `anovaModelType = "randomEffect"` (default), $F_P = \mathrm{MS}_P / \mathrm{MS}_{PO}$ and $F_O = \mathrm{MS}_O / \mathrm{MS}_{PO}$; under `"fixedEffect"`, both use $\mathrm{MS}_R$ in the denominator. Always $F_{PO} = \mathrm{MS}_{PO} / \mathrm{MS}_R$.
  - **Interaction retained ($p_{PO} < \alpha_{\mathrm{remove}}$, default $0.05$):**

```math
\hat{\sigma}^2_{\mathrm{repeat}} = \max(0,\, \mathrm{MS}_R), \quad
\hat{\sigma}^2_O = \max\!\left(0,\, \frac{\mathrm{MS}_O - \mathrm{MS}_{PO}}{b r}\right), \quad
\hat{\sigma}^2_{PO} = \max\!\left(0,\, \frac{\mathrm{MS}_{PO} - \mathrm{MS}_R}{r}\right), \quad
\hat{\sigma}^2_{\mathrm{part}} = \max\!\left(0,\, \frac{\mathrm{MS}_P - \mathrm{MS}_{PO}}{a r}\right) \tag{1.2}
```

with $\hat{\sigma}^2_{\mathrm{reprod}} = \hat{\sigma}^2_O + \hat{\sigma}^2_{PO}$ and $\hat{\sigma}^2_{\mathrm{gauge}} = \hat{\sigma}^2_{\mathrm{repeat}} + \hat{\sigma}^2_{\mathrm{reprod}}$.
  - **Interaction pooled ($p_{PO} \ge \alpha_{\mathrm{remove}}$):** Refits additive two-way ANOVA with $\mathrm{SS}_{R2} = \mathrm{SS}_{\mathrm{total}} - \mathrm{SS}_P - \mathrm{SS}_O$, $\mathrm{df}_{R2} = \mathrm{df}_{\mathrm{total}} - \mathrm{df}_P - \mathrm{df}_O$, $\mathrm{MS}_{R2} = \mathrm{SS}_{R2} / \mathrm{df}_{R2}$, setting $\hat{\sigma}^2_{\mathrm{repeat}} = \max(0, \mathrm{MS}_{R2})$, $\hat{\sigma}^2_{\mathrm{reprod}} = \hat{\sigma}^2_O = \max(0, (\mathrm{MS}_O - \mathrm{MS}_{R2}) / (b r))$, and $\hat{\sigma}^2_{\mathrm{part}} = \max(0, (\mathrm{MS}_P - \mathrm{MS}_{R2}) / (a r))$.
- **Type 3 (single operator / automated gauge, $a = 1$):** One-way ANOVA (`Part`, `Repeatability`) with $\hat{\sigma}^2_{\mathrm{gauge}} = \hat{\sigma}^2_{\mathrm{repeat}} = \mathrm{MS}_R$, $\hat{\sigma}^2_{\mathrm{reprod}} = 0$, and $\hat{\sigma}^2_{\mathrm{part}} = \max(0, (\mathrm{MS}_P - \mathrm{MS}_R) / r)$.
- **Total variation, study variation & $\mathrm{ndc}$:** $\hat{\sigma}^2_{\mathrm{total}} = \hat{\sigma}^2_{\mathrm{gauge}} + \hat{\sigma}^2_{\mathrm{part}}$ (or $\sigma_{\mathrm{hist}}^2$ when `processVariationReference = "historicalSd"`, in which case $\hat{\sigma}^2_{\mathrm{part}} = \sigma_{\mathrm{hist}}^2 - \hat{\sigma}^2_{\mathrm{gauge}}$). Study variation is $\mathrm{SV}_j = M \hat{\sigma}_j$, where $M$ is `studyVarianceMultiplierValue` (default $6$) under `"sd"` or $|2\Phi^{-1}((1 - p)/2)|$ under `"percent"` (`_study_var_multiplier`). Percent study variation is $\mathrm{SV}_j / \max_\ell \mathrm{SV}_\ell \times 100$, percent tolerance is $\mathrm{SV}_j / T \times 100$, and the AIAG number of distinct categories (`_ndc`) is:

```math
\mathrm{ndc} = \max\!\left(1,\, \left\lfloor 1.41\, \frac{\hat{\sigma}_{\mathrm{part}}}{\hat{\sigma}_{\mathrm{gauge}}} \right\rfloor\right) \tag{1.3}
```

Optional Range and X-bar charts by operator are diagnostic control charts computed across cells using `control_chart_calculations(..., xbar_sd_type="r", stages_separate_calculation=False, stages_as_runs=False)` rather than an alternative variance-component estimator.

### 1.3 Nested (Non-Replicable / Destructive) Gauge R&R (`msaGaugeRRnonrep`)

Implemented in `_compute_nested_gauge_rr` for balanced nested designs (`Operator`, `Part(Operator)`, `Repeatability`) with $a \ge 2$ operators, $b$ parts per operator, and $r \ge 2$ replicates ($\mathrm{df}_O = a - 1$, $\mathrm{df}_{P(O)} = a(b - 1)$, $\mathrm{df}_R = ab(r - 1)$):

```math
\begin{aligned}
F_O &= \frac{\mathrm{MS}_O}{\mathrm{MS}_{P(O)}}, \qquad F_{P(O)} = \frac{\mathrm{MS}_{P(O)}}{\mathrm{MS}_R} \\
\hat{\sigma}^2_{\mathrm{repeat}} &= \max(0,\, \mathrm{MS}_R), \qquad
\hat{\sigma}^2_{\mathrm{reprod}} = \max\!\left(0,\, \frac{\mathrm{MS}_O - \mathrm{MS}_{P(O)}}{b r}\right), \qquad
\hat{\sigma}^2_{\mathrm{part}} = \max\!\left(0,\, \frac{\mathrm{MS}_{P(O)} - \mathrm{MS}_R}{r}\right)
\end{aligned} \tag{1.4}
```

with $\hat{\sigma}^2_{\mathrm{gauge}} = \hat{\sigma}^2_{\mathrm{repeat}} + \hat{\sigma}^2_{\mathrm{reprod}}$ and identical study variation, historical SD, tolerance, and $\mathrm{ndc}$ definitions as Eq. `(1.3)`.

### 1.4 Type 4 Gauge Linearity & Bias (`msaGaugeLinearity`)

Implemented in `_compute_gauge_linearity`. For parts $i = 1, \dots, g$ with unique reference value $r_i$ and $n_i \ge 2$ measurements $y_{ij}$, individual biases are $b_{ij} = y_{ij} - r_i$ and part mean bias is $\bar{b}_i = \bar{y}_i - r_i$ (tested via one-sample $t$ test against $0$). Following AIAG/Minitab convention, the **Total** row tests overall mean bias $\bar{b}$ using the pooled within-part repeatability standard deviation:

```math
s_{\mathrm{pool}} = \sqrt{\frac{\sum_{i=1}^g (n_i - 1) s_i^2}{\sum_{i=1}^g (n_i - 1)}}, \qquad
t_{\mathrm{total}} = \frac{\bar{b}}{s_{\mathrm{pool}} / \sqrt{N}}, \qquad \mathrm{df} = N - g \tag{1.5}
```

Linearity fits OLS regression $b_{ij} = \beta_0 + \beta_1 r_i + \varepsilon_{ij}$ ($\mathrm{df}_{\mathrm{res}} = N - 2$), reporting $\hat{\beta}_0, \hat{\beta}_1$, standard errors, $t$ statistics, p-values, residual SE $S$, $R^2$, and 95% pointwise confidence band $\hat{b}(r) \pm t_{0.975, N - 2} S \sqrt{1/N + (r - \bar{r})^2 / S_{rr}}$. When `manualProcessVariation = True` with value $\mathrm{PV} > 0$, `%Bias` $= |\bar{b}| / \mathrm{PV} \times 100$, $\mathrm{Linearity} = |\hat{\beta}_1| \mathrm{PV}$, and `%Linearity` $= |\hat{\beta}_1| \times 100$.

### 1.5 Test–Retest / Short Gauge Range Method (`msaTestRetest`)

Implemented in `_compute_test_retest`. Given $n$ parts each measured twice $(m_{i1}, m_{i2})$:

```math
\bar{R} = \frac{1}{n}\sum_{i=1}^n |m_{i1} - m_{i2}|, \qquad
\mathrm{GRR} = \frac{\bar{R}}{d_2^{\ast}(n)}, \qquad
\%\mathrm{GRR}_{\mathrm{PSD}} = \frac{\mathrm{GRR}}{\sigma_{\mathrm{proc}}}, \qquad
\%\mathrm{GRR}_{\mathrm{Tol}} = \frac{\mathrm{GRR}}{T / 6} \tag{1.6}
```

where $d_2^{\ast}(n)$ is the exact AIAG finite-study constant for $2$ trials (`_TEST_RETEST_D2_TABLE` for $1 \le n \le 20$, from $1.41421$ down to $1.14437$, and $1.12838$ for $n > 20$).

### 1.6 Attribute Agreement Analysis (`msaAttribute`)

Implemented in `_compute_attribute_agreement` for balanced designs of $O$ appraisers, $P$ parts, and $m$ trials per appraiser per part (with optional known standard per part):

- **Exact 95% Clopper–Pearson CIs (`_aaa_ci_single`):** For $M$ exact matches out of $P$ parts, $[B_{0.025}(M, P - M + 1), B_{0.975}(M + 1, P - M)] \times 100$ (with boundary values $0$ at $M = 0$ and $100$ at $M = P$), evaluated for Within Appraisers, Between Appraisers, Each Appraiser vs. Standard, and All Appraisers vs. Standard.
- **Study Effectiveness Summary (binary ratings + standard + $m > 1$):** Effectiveness (% all-trial matches vs. standard), Miss rate (% ratings of non-conforming standard parts called good), and False alarm rate (% ratings of good standard parts called bad), classified via AIAG thresholds (Acceptable: $\ge$ 90% / $\le$ 2% / $\le$ 5%; Marginal: $\ge$ 80% / $\le$ 5% / $\le$ 10%).
- **Cohen's $\kappa$ (`_cohens_kappa_vectors`) & All-Trial-Pairs Correlations (`_all_trial_pairs_cor`):** Unweighted $\kappa = (p_o - p_e) / (1 - p_e)$ per appraiser vs. standard and pooled across all appraisers, plus pairwise Pearson correlation across all $m^2$ trial pairings per part (on numeric values or binary indicators of `positiveReference`).
- **Fleiss' $\kappa$ (`_fleiss_kappa_matrix`):** For $N$ parts and $k$ rating columns with category counts $n_{ij}$:

```math
\bar{P} = \frac{1}{N} \sum_{i=1}^N \frac{\sum_j n_{ij}^2 - k}{k(k - 1)}, \qquad
\bar{P}_e = \sum_j \left(\frac{\sum_i n_{ij}}{N k}\right)^2, \qquad
\kappa_F = \frac{\bar{P} - \bar{P}_e}{1 - \bar{P}_e} \tag{1.7}
```

computed within each appraiser ($k = m$), each appraiser vs. standard (averaged over $m$ single-trial pairs), and between all appraisers ($k = O m$).
- **Kendall's $\tau_b$ (`_kendall_tau_between`):** Requires non-binary numeric or consistently ordered ordinal ratings (`_ordinal_scale_merge`). Between two appraisers $(X, Y) \in \mathbb{R}^{P \times m}$, evaluates exact tie-adjusted $\tau_b$ across all same-part trial combinations; appraiser vs. standard averages `scipy.stats.kendalltau(..., variant="b")` across the $m$ trials.

### 1.7 Probability of Detection (`probabilityOfDetection`)

Implemented in `_fit_pod_glm`. Models binary hit/miss detection outcomes $y_i \in \lbrace 0, 1 \rbrace$ against a continuous covariate $x_i$ (or $\ln(x_i)$ when `logTransformedCovariate = True`, stacking multiple binary outcome columns if supplied) using a binomial GLM fit via `jasp_stats.fit_glm_irls` (`max_iter = 50`, `tol = 1e-10`):

```math
g(\pi_i) = \beta_0 + \beta_1 x_i, \qquad g \in \lbrace \mathrm{logit},\; \mathrm{probit},\; \mathrm{cloglog},\; \mathrm{loglog} \rbrace \tag{1.8}
```

where the `loglog` link $g(\pi) = -\ln(-\ln(\pi))$ is evaluated identically as sign-flipped `cloglog` on $1 - y$. Pointwise $(1 - \alpha)$ Wald confidence ribbons invert the link-scale normal interval:

```math
\mathrm{CI}(\pi(x)) = g^{-1}\!\left(\hat{\eta}(x) \pm z_{1 - \alpha/2} \sqrt{\widehat{\mathrm{Var}}(\hat{\beta}_0) + 2 x\, \widehat{\mathrm{Cov}}(\hat{\beta}_0, \hat{\beta}_1) + x^2\, \widehat{\mathrm{Var}}(\hat{\beta}_1)}\right) \tag{1.9}
```

Custom horizontal asymptotes solve $x^{\ast} = (g(p^{\ast}) - \hat{\beta}_0) / \hat{\beta}_1$ for any user-specified target probability $p^{\ast} \in (0, 1)$ (e.g., $a_{90}$ at $p^{\ast} = 0.90$), and vertical asymptotes evaluate $\hat{p} = g^{-1}(\hat{\beta}_0 + \hat{\beta}_1 x^{\ast})$.

---

## 2. QML Option Mapping & Defaults

| Analysis ID | UI / QML Option | Python Field | Default | Role |
|---|---|---|---|---|
| `msaType1Gauge` | `measurement`, `referenceValue`, `toleranceRange`, `percentToleranceForCg`, `studyVarianceMultiplier` | `measurement`, `reference_value`, `tolerance_range`, `percent_tolerance_for_cg`, `study_variance_multiplier` | `""`, `0.0`, `1.0`, `20.0`, `6.0` | Sets reference master $r$, tolerance $T$, allowance $k$, and variation multiplier $M$. |
| `msaType1Gauge` | `biasTable`, `tTest`, `tTestCiLevel`, `runChart*`, `histogram*` | `bias_table`, `t_test`, `t_test_ci_level`, `run_chart*`, `histogram*` | `True`, `True`, `0.95`, run chart `True`, histogram `False` (`"sturges"`) | Toggles capability/bias tables, bias $t$ test, run chart, and bias histogram. |
| `msaGaugeRR` | `dataFormat`, `type3`, `anova`, `anovaModelType`, `anovaAlphaForInteractionRemoval` | `data_format`, `type3`, `anova`, `anova_model_type`, `anova_alpha_for_interaction_removal` | `"longFormat"`, `False`, `True`, `"randomEffect"`, `0.05` | Configures long/wide input, Type 2 vs. Type 3 study, random vs. fixed ANOVA denominators, and interaction pooling threshold. |
| `msaGaugeRR`, `msaGaugeRRnonrep` | `processVariationReference`, `historicalSdValue`, `tolerance*`, `studyVarianceMultiplier*` | `process_variation_reference`, `historical_sd_value`, `tolerance*`, `study_variance_multiplier_*` | `"studySd"`, `3.0`, `False` (`10.0` / `1.0`), `"sd"` (`6.0`) | Controls total variation reference, `% Tolerance`, and study variation scaling. |
| `msaGaugeRR`, `msaGaugeRRnonrep` | `varianceComponentsGraph`, `rChart`, `xBarChart`, `partMeasurementPlot*`, `operatorMeasurementPlot`, `trafficLightChart`, `report*` | `variance_components_graph`, `r_chart`, `x_bar_chart`, `part_measurement_plot*`, `operator_measurement_plot`, `traffic_light_chart`, `report*` | VarComp `True`, diagnostics/report `False` | Enables variance bar graph, control charts (with `ControlChartRulesMixin`), scatter/interaction/boxplots, traffic-light chart, and report mode. |
| `msaGaugeLinearity` | `part`, `measurement`, `standard`, `linearityTable`, `biasTable`, `linearityAndBiasPlot`, `manualProcessVariation*`, `percentProcessVariationPlot` | `part`, `measurement`, `standard`, `linearity_table`, `bias_table`, `linearity_and_bias_plot`, `manual_process_variation*`, `percent_process_variation_plot` | Tables/plot `True`, `manualProcessVariation = False` (`1.0`), `%PV` plot `False` | Controls bias table, OLS linearity regression, plot, and `% Bias` / `% Linearity` scaling. |
| `msaTestRetest` | `dataFormat`, `manualProcessSd*`, `tolerance*`, `repeatabilityAndReproducibilityTable`, `runChartPart`, `scatterPlotMeasurement*`, `rChart`, `trafficLightChart` | `data_format`, `manual_process_sd*`, `tolerance*`, `repeatability_and_reproducibility_table`, `run_chart_part`, `scatter_plot_measurement*`, `r_chart`, `traffic_light_chart` | `"longFormat"`, table & scatter `True` (fit line `True`), others `False` | Selects 2-column wide or 2-operator long data and diagnostics for the short gauge range method. |
| `msaAttribute` | `dataFormat`, `positiveReference`, `positiveReferenceCategory`, `cohensKappa`, `fleissKappa`, `kendallsTau` | `data_format`, `positive_reference`, `positive_reference_category`, `cohens_kappa`, `fleiss_kappa`, `kendalls_tau` | `"longFormat"`, `""`, `"accept"`, kappas/tau `False` | Controls agreement CIs, binary effectiveness/miss/false-alarm rates, Cohen's $\kappa$, Fleiss' $\kappa$, and Kendall's $\tau_b$. |
| `probabilityOfDetection` | `outcome`, `covariate`, `linkFunction`, `logTransformedCovariate`, `modelFitTable` | `outcome`, `covariate`, `link_function`, `log_transformed_covariate`, `model_fit_table` | `[]`, `""`, `"logit"`, `False`, `False` | Configures binomial GLM link (`logit`, `probit`, `cloglog`, `loglog`), log covariate transform, and AIC table. |
| `probabilityOfDetection` | `detectionPlot*`, `xAxisTicksType`, `logarithmic{X,Y}Axis`, `horizontalAsymptotes`, `verticalAsymptotes` | `detection_plot_*`, `x_axis_ticks_type`, `logarithmic_*_axis`, `horizontal_asymptotes`, `vertical_asymptotes` | Data rug `True`, density `True`, CI `False` (`0.95`), `"dataBased"`, `[]` | Configures detection plot display, pointwise Wald CI ribbon, KDE densities, and custom asymptote tables/lines. |

---

## 3. Data Preprocessing, Scaling, Factor Encoding, Guardrails & Caching

1. **Preserved factor ordering & D11 decoding:** All part, operator, and binary outcome orderings use `jasp.factor_levels(...)` (preserving `pl.Enum` order instead of sorting alphabetically; `msaAttribute` uses appearance order in wide format and factor order in long format to match `jaspQualityControl`). Column labels are decoded via `decode_col` and dynamic keys via `slug`.
2. **Design & data guardrails:**
   - **No infinities:** All seven analyses reject `±Inf` in numeric measurement/covariate columns.
   - **Balanced designs:** `msaGaugeRR` rejects missing values, single-operator datasets unless `type3 = True`, unbalanced operator-by-part cells, and $< 2$ replicates. `msaGaugeRRnonrep` requires $\ge 2$ operators, equal parts per operator, equal replicates per part, and $\mathrm{df} \ge 1$ for every ANOVA source. `msaAttribute` requires complete non-missing data, balanced appraiser-by-part trial counts, and a unique standard per part.
   - **`msaGaugeLinearity`:** Applies listwise NA exclusion, requires a 1-to-1 reference value per unique part, $\ge 2$ measurements per part, nonzero within-part variance, $\ge 2$ distinct reference values, and numerical rank check $\lVert r - \bar{r} \rVert_2 > 10^{-7}\max(\lVert r \rVert_2, 1)$ for OLS linearity.
   - **`msaTestRetest`:** Listwise NA exclusion; requires exactly two measurement columns (wide) or two observed operators (long) with exactly one reading per part per set.
   - **`probabilityOfDetection`:** Listwise NA exclusion across covariate and all outcome columns; requires $\ge 3$ complete observations, nonzero covariate variance, nonnegative covariate when `logarithmicXAxis` or `logTransformedCovariate` is active, and $\le 2$ observed outcome levels (coding the 2nd level as $1$ to match `stats::glm`).
3. **Content-addressed caching (`@jasp.step(cache="auto")`):** `_compute_type1_gauge`, `_compute_crossed_gauge_rr`, `_compute_nested_gauge_rr`, `_compute_gauge_linearity`, `_compute_attribute_agreement`, `_compute_test_retest`, and `_fit_pod_glm` cache every statistical computation cleanly separated from Vega-Lite chart assembly.

---

## 4. Output Tables, Plots & Footnotes

- **`msaType1Gauge`:** Run chart with mean, reference, $\pm(M/2)s$, and tolerance limit lines (with vertical label repulsion and interactive `jasp_select` row selection), **Basic statistics** table, **Capability** table ($C_g$, $C_{gk}$, `%Var`), **t-test of observed bias against 0** table, and optional **Bias histogram** (Sturges/Scott/FD/Doane/manual bins via `jasp_graphs.histogram_bin_edges`).
- **`msaGaugeRR` & `msaGaugeRRnonrep`:** One-way / two-way / nested **ANOVA** table(s) (plus reduced no-interaction table when $p_{PO} \ge \alpha_{\mathrm{remove}}$), **Variance components** table, **Gauge evaluation** table (SD, Study variation, `% Study variation`, optional `% Tolerance`, plus $\mathrm{ndc}$ and multiplier footnotes), **Components of variation** grouped bar chart, optional Range and X-bar charts + violation tables, Measurements by part / operator / interaction / pairwise operator scatter matrix plots, **Traffic light chart** (green $\le$ 10%, yellow 10–30%, red $>$ 30%), and unified Report mode.
- **`msaGaugeLinearity`:** **Gauge bias** table (per part + Total with pooled-repeatability p-value), **Regression model**, **Regression equation**, and **Gauge linearity** tables, **Bias and linearity** scatter plot with 95% $t$ ribbon, and optional **Percentage process variation graph**.
- **`msaTestRetest`:** **Short gauge study** table ($n$, $\bar{R}$, $d_2$, $\mathrm{GRR}$, `%GRR`), **Run chart of parts**, **Scatterplot of 1st vs 2nd measurement** (with diagonal identity, OLS fit, optional deterministic jitter overlay), **Range chart by part** + violation table, and **Traffic light chart**.
- **`msaAttribute`:** **Within appraisers**, **Between appraisers**, **Each appraiser vs standard**, and **All appraisers vs standard** agreement tables with 95% Clopper–Pearson CIs and error-bar plots; optional **Study effectiveness summary** (with AIAG threshold footnotes), **Cohen's kappa** + **Correlations between appraisers' ratings**, **Fleiss' kappa**, and **Kendall's tau** tables (with ordinal level-order footnote).
- **`probabilityOfDetection`:** **Parameter Estimates** table (with IWLS non-convergence and single-category footnotes), optional **Fit Table** (AIC), **Detection Plot** (fitted curve, pointwise Wald CI ribbon, covariate KDE curves via `jasp_graphs.gaussian_kde`, rug or jittered points, orange horizontal and green vertical asymptote L-lines), and **Horizontal / Vertical asymptotes** coordinate tables.

---

## 5. Known Differences vs. `jaspQualityControl` R & Reference R Packages

| Area | `jaspQualityControl` R + `SixSigma` / `psych` / `irr` / `stats` | `jasp-quality-control` (Python NG) |
|---|---|---|
| **Probability of Detection Scope** | `jaspQualityControl` implements binary hit/miss POD via `stats::glm(..., family = binomial(link))` with custom asymptotes and Wald CI ribbons (no separate continuous $\hat{a}$ vs. $a$ regression or Cheng–Iles / profile-LR $a_{90/95}$ bounds). | Exact match: implements hit/miss binomial GLM (`logit`, `probit`, `cloglog`, `loglog`) via `jasp_stats.fit_glm_irls` with link-scale Wald CI ribbons and arbitrary horizontal/vertical asymptote tables. |
| **Attribute Agreement Rank Statistic** | Uses Kendall's $\tau_b$ (all same-part trial combinations between appraisers and trial-averaged $\tau_b$ vs. standard) rather than Kendall's $W$. | Exact match: computes tie-adjusted Kendall's $\tau_b$ with topological ordinal-scale merging (`_ordinal_scale_merge`) matching `.msaAttributeOrdinalScale`. |
| **Gauge R&R Estimation Method** | `msaGaugeRR` uses balanced ANOVA variance components (never the Xbar-R method for variance estimation; Xbar and R charts are diagnostic plots). | Exact match: computes ANOVA variance components (with automatic pooling when $p_{PO} \ge \alpha_{\mathrm{remove}}$) and delegates diagnostic X-bar/R charts to `control_chart_calculations`. |
| **Report Mode & Interactive Plots** | Composite static `gridExtra` image in report mode and static `ggplot2` plots. | Structured native report tables and interactive theme-free Vega-Lite v6 plots supporting hover tooltips and `jasp_select` row linking on point layers. |
